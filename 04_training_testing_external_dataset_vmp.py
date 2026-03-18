
import os
import bvbabel
import numpy as np
from sklearn.model_selection import cross_val_score, StratifiedKFold, permutation_test_score

from sklearn import svm

# Select one of the 3 taskpairs here for analysis
TASK_PAIR = 'MT-MC'
#TASK_PAIR= 'MT-MR'
#TASK_PAIR = 'MC-MR'

# Apply feature selection?
APPLY_FEATURE_SELECTION = True # If false, it will do whole-brain for featureselection


# Get the OPTCLA2 probability mask made binary
FILE_PROBABILITY_MAPS = r"C:\Users\P70062819\Documents\BrainVoyager\Data OPTCLA 2 MNI\Home\MultistudyGLM_unaligned_ProbabilisticMaps.vmp"


header_probmap, prob_data = bvbabel.vmp.read_vmp(FILE_PROBABILITY_MAPS)
#print(header_probmap)
print(prob_data.shape)
prob_data = prob_data.reshape(-1, prob_data.shape[-1])
print("Shape OPTCLA probmasks data: ", prob_data.shape)


TASK_MT_probmask = prob_data[:, 1].astype(bool)
TASK_MC_probmask = prob_data[:, 2].astype(bool)
TASK_MR_probmask = prob_data[:, 4].astype(bool)

#selected_features = prob_data # ALL TASKS
#print("All tasks in one prob map: ", selected_features.shape)
print(TASK_MR_probmask.shape)

cv_scores = []
permutation_scores = []
permutation_pvalues = []

for participant in range(18,23): # Define which participants to analyse here.

    # GET AMAIA data (21 participants, 8 trials each)
    FILE_OPTNIRS = rf"C:\Users\P70062819\Documents\BrainVoyager\AMAIA\OptNirs_P{participant:02}_EPI_SCCTBL_3DMCTS_THPGLMF3c_256_trilin_3x1.0_MNI_IS-MC-MR_GLM-2G_PreOn-1-PostCond-6_LT_z-t_Trials.vmp"
    #FILE_OPTNIRS = rf"C:\Users\P70062819\Documents\BrainVoyager\AMAIA\OptNirs_P01_EPI_SCCTBL_3DMCTS_THPGLMF3c_256_trilin_3x1.0_MNI_IS-MC-MR_GLM-2G_PreOn-1-PostCond-6_LT_z-t_Trials_WBmasked.vmp"
    header_optnirs, optnirs_data = bvbabel.vmp.read_vmp(FILE_OPTNIRS)
    test = optnirs_data[:,:,:,1].reshape(-1)
    print("test shape: ", test.shape)
    optnirs_data = optnirs_data.reshape(-1, optnirs_data.shape[-1])
    print("Shape opnirs data: ", optnirs_data.shape)

    MT = optnirs_data[:,0:8]
    MC = optnirs_data[:,8:16]
    MR = optnirs_data[:, 16:24]

    # Create taskpair data for cv and labels
    if TASK_PAIR == 'MT-MC':
        data = optnirs_data[:,0:16].T # MT-MC
        merged_probmasks = TASK_MT_probmask | TASK_MC_probmask

    if TASK_PAIR == 'MT-MR':
        data = np.hstack([MT, MR]).T  # MT-MR
        merged_probmasks = TASK_MT_probmask | TASK_MR_probmask
    if TASK_PAIR == 'MC-MR':
        data = optnirs_data[:, 8:24].T  # MC-MR
        merged_probmasks = TASK_MC_probmask | TASK_MR_probmask

    selected_features = merged_probmasks
    print("Selected features after mask: ", selected_features.shape)

    labels = arr = np.array([1]*8 + [0]*8)
    #print(data.shape)

    #M Apply OPTCLA2 mask to external  dataset
    if APPLY_FEATURE_SELECTION:
        data = data[:,selected_features] # Otherwise it will do whole-brain

        print("Data after mask: ", data.shape)

        print("You asked to keep", selected_features.sum(), "of", selected_features.size, "voxels")

        for name, m in [("MT", TASK_MT_probmask), ("MC", TASK_MC_probmask), ("MR", TASK_MR_probmask)]:
            print(name, "mask keeps", m.sum(), "of", m.size, "voxels")


    # Cross-validation with 4 folds
    clf = svm.SVC(kernel='linear', C=1, random_state=42)
    scores = cross_val_score(clf, data, labels, cv=4)
    print(f"\nP{participant:02} {TASK_PAIR}: {scores.mean():.2f} accuracy with a standard deviation of {scores.std():.2f}")
    cv_scores.append(scores)

    # 2) Permutation test
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    score, perm_scores, pvalue = permutation_test_score(
        clf,
        data,
        labels,
        cv=cv,
        n_permutations=1000,
        n_jobs=-1,
        scoring='accuracy',
        random_state=42
    )

    permutation_scores.append(perm_scores)
    permutation_pvalues.append(pvalue)
    print(f"Permutation p-value: {pvalue:.3f}")

print(f"\nCross-validated accuracy scores {TASK_PAIR} (mean over folds):")
for i, scores in enumerate(cv_scores, start=1):
    print(f"P{i:02}:\t{scores.mean():.4f}")


# Permutation
print(f"\nPermutation test scores {TASK_PAIR} (mean null‐dist) and p‐values:")
for i, (perm_scores, pval) in enumerate(zip(permutation_scores, permutation_pvalues), start=1):
    print(f"P{i:02}:\t{perm_scores.mean():.4f}\tp = {pval:.3f}")
