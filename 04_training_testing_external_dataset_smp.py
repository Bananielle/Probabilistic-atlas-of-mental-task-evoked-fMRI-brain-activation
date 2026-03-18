
import os
import bvbabel
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import train_test_split
from sklearn.model_selection import cross_val_score, StratifiedKFold, permutation_test_score

from sklearn import svm

# Select one of the 3 taskpairs here for analysis
TASK_PAIR = 'MT-MC'
#TASK_PAIR= 'MT-MR'
#TASK_PAIR = 'MC-MR'

# Apply feature selection?
APPLY_FEATURE_SELECTION = True # If false, it will do whole-brain for featureselection


# Get the OPTCLA2 probability mask made binary
FILE_PROBABILITY_MAPS_LH = r"C:\Users\P70062819\Documents\BrainVoyager\Data OPTCLA 2 MNI\Home\Bvbabel\MTC_GLM_Aligned_ProbabilityMaps_LH_colored_binary_masks_bvbabel.smp"
FILE_PROBABILITY_MAPS_RH = r"C:\Users\P70062819\Documents\BrainVoyager\Data OPTCLA 2 MNI\Home\Bvbabel\MTC_GLM_Aligned_ProbabilityMaps_RH_colored_binary_masks_bvbabel.smp"

# OR use the merged probabilistc map of all 7 tasks
#FILE_PROBABILITY_MAPS_LH = r"C:\Users\P70062819\Documents\BrainVoyager\Data OPTCLA 2 MNI\Home\Bvbabel\MTC_GLM_Aligned_LH_probability_map_of_all_tasks.smp"
#FILE_PROBABILITY_MAPS_RH = r"C:\Users\P70062819\Documents\BrainVoyager\Data OPTCLA 2 MNI\Home\Bvbabel\MTC_GLM_Aligned_RH_probability_map_of_all_tasks.smp"


header_probmap_LH, binary_mask_data_LH = bvbabel.smp.read_smp(FILE_PROBABILITY_MAPS_LH)
header_probmap_RH, binary_mask_data_RH = bvbabel.smp.read_smp(FILE_PROBABILITY_MAPS_RH)
print(binary_mask_data_LH.shape)
binary_mask_data_combined = np.concatenate((binary_mask_data_LH,binary_mask_data_RH))
print(binary_mask_data_combined.shape)


TASK_MT = binary_mask_data_combined[:, 0].astype(bool)
TASK_MC = binary_mask_data_combined[:, 1].astype(bool)
TASK_MR = binary_mask_data_combined[:, 2].astype(bool)

#selected_features = binary_mask_data_combined # ALL TASKS
#print("All tasks in one prob map: ", selected_features.shape)

cv_scores = []
permutation_scores = []
permutation_pvalues = []

for participant in range(1,17): # Define which participants to analyse here.

    # GET AMAIA data (21 participants, 8 trials each)
    FILE_OPTNIRS_LH = rf"C:\Users\P70062819\Documents\BrainVoyager\AMAIA\P{participant:02}\OptNirs_P{participant:02}_EPI_SCCTBL_3DMCTS_THPGLMF3c_256_trilin_3x1.0_MNI_IS-MC-MR_GLM-2G_PreOn-1-PostCond-6_LT_z-t_Trials_LH.smp"
    FILE_OPTNIRS_RH = rf"C:\Users\P70062819\Documents\BrainVoyager\AMAIA\P{participant:02}\OptNirs_P{participant:02}_EPI_SCCTBL_3DMCTS_THPGLMF3c_256_trilin_3x1.0_MNI_IS-MC-MR_GLM-2G_PreOn-1-PostCond-6_LT_z-t_Trials_RH.smp"
    header_optnirs_LH, optnirs_data_LH = bvbabel.smp.read_smp(FILE_OPTNIRS_LH)
    header_optnirs_RH, optnirs_data_RH = bvbabel.smp.read_smp(FILE_OPTNIRS_RH)
    #print(optnirs_data.shape)
    optnirs_data_combined = np.concatenate((optnirs_data_LH,optnirs_data_RH))

    MT = optnirs_data_combined[:,0:8]
    MC = optnirs_data_combined[:,8:16]
    MR = optnirs_data_combined[:, 16:24]

    # Create taskpair data for cv and labels
    if TASK_PAIR == 'MT-MC':
        data = optnirs_data_combined[:,0:16].T # MT-MC
        merged_mask = TASK_MT | TASK_MC
    if TASK_PAIR == 'MT-MR':
        data = np.hstack([MT, MR]).T  # MT-MR
        merged_mask = TASK_MT | TASK_MR
    if TASK_PAIR == 'MC-MR':
        data = optnirs_data_combined[:, 8:24].T  # MC-MR
        merged_mask = TASK_MC | TASK_MR

    selected_features = merged_mask

    labels = arr = np.array([1]*8 + [0]*8)
    #print(data.shape)

    #M Apply OPTCLA2 mask to external dataset
    if APPLY_FEATURE_SELECTION:
        data = data[:, selected_features]  # Otherwise it will do whole-brain

        print("Selected", selected_features.sum(), "of", selected_features.size, "voxels")

        for name, m in [("MT", TASK_MT), ("MC", TASK_MC), ("MR", TASK_MR)]:
            print(name, "mask keeps", m.sum(), "of", m.size, "voxels")

    # Cross-validation with 4 folds
    clf = svm.SVC(kernel='linear', C=1, random_state=42)
    scores = cross_val_score(clf, data, labels, cv=4)
    print(f"\nP{participant:02} (MT-MC): {scores.mean():.2f} accuracy with a standard deviation of {scores.std():.2f}")
    cv_scores.append(scores)

    # 2) Permutation test
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    score, perm_scores, pvalue = permutation_test_score(
        clf,
        data,
        labels,
        cv=cv,
        n_permutations=1,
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
