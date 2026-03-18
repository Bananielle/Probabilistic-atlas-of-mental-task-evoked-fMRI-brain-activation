
import os
import bvbabel
import numpy as np
from scipy.spatial.distance import dice
from scipy.stats import spearmanr
from sklearn import svm

TASKNAME = "IS"  # IS, MC, or MR - note IS = MT (inner speech,mental talking)
task_map = {"IS": 0, "MC": 1, "MR": 2}
TASK = task_map[TASKNAME]

results_binary_dice = []
results_corr = []
results_corr_p_value = []




########################################################################
# Create masks from the probabilistic maps
FILENAME_PROBABILISTIC_MAPS_LH =  "C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/MTC_GLM_Aligned_ProbabilityMaps_LH_colored.smp"
FILENAME_PROBABILISTIC_MAPS_RH =  "C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/MTC_GLM_Aligned_ProbabilityMaps_RH_colored.smp"
header_LH, data_LH = bvbabel.smp.read_smp(FILENAME_PROBABILISTIC_MAPS_LH)
header_RH, data_RH = bvbabel.smp.read_smp(FILENAME_PROBABILISTIC_MAPS_RH)
#pprint(header)


data_combined = np.concatenate((data_LH,data_RH))
#print(data_combined.shape)        # (number_of_maps, number_of_vertices)

# For AMAIA
rest = data_combined[:,TASK]
#rest = data_RH[:,TASK] # LH

# Create a binary mask for each map
binary_masks = np.zeros_like(data_combined,dtype=np.uint8)
threshold = 30 # 30%
for task in range(7):
    mask = (data_combined[:,task] > threshold).astype(np.uint8)
    binary_masks[:,task] = mask

   # print(mask)

# # Save SMPs
# basename = FILENAME_PROBABILISTIC_MAPS_LH.split(os.extsep, 1)[0]
# outname = "{}_binary_masks_bvbabel.smp".format(basename)
# bvbabel.smp.write_smp(outname, header_LH, binary_masks) # TODO binary mask is now combined LH RH! Need to rewrite if I want to save LH RH maps separately...
# print("New SMP saved.")

# Remove 0s from mask (for feature selection later)
masked_data = np.array(data_combined[:,0]) * mask
print("Masked data: ",masked_data)
new_data = masked_data[masked_data!=0]
print("Masked data without zeros: ", new_data)
print("New size of data: ", new_data.shape)

###########################################################
# Calculate spatial similarity with AMAIA dataset"


FILE_OPTNIRS_LH = rf"C:\Users\P70062819\Documents\BrainVoyager\AMAIA\{TASKNAME}_IndividualMaps_LH.smp"
FILE_OPTNIRS_RH = rf"C:\Users\P70062819\Documents\BrainVoyager\AMAIA\{TASKNAME}_IndividualMaps_RH.smp"
print("Using ", FILE_OPTNIRS_LH)
header_optnirs_LH, data_OPTNIRS_LH = bvbabel.smp.read_smp(FILE_OPTNIRS_LH)
header_optnirs_RH, data_OPTNIRS_RH = bvbabel.smp.read_smp(FILE_OPTNIRS_RH)
print(header_optnirs_LH)
print(data_OPTNIRS_LH.shape)
print(data_OPTNIRS_LH.shape)

data_OPTNIRS_combined = np.concatenate((data_OPTNIRS_LH,data_OPTNIRS_RH))

for participant in range (0,21):
    leaveoneout = data_OPTNIRS_combined[:,participant]
    #leaveoneout = data_OPTNIRS_RH[:, participant]
    print("Leaveoneout:" , leaveoneout.shape)


    # Calculate continous dice coefficient and correlation
    result_binary_dice = dice(leaveoneout>0,rest>0) # Maps have to be binary
    result_corr,p = spearmanr(leaveoneout,rest)
    # print(result_dice)
    #print(result_corr)

    results_binary_dice.append(result_binary_dice)
    results_corr.append(result_corr)
    results_corr_p_value.append(p)

mean_binary_dice = np.array(results_binary_dice).mean()
mean_correlation = np.array(results_corr).mean()
mean_p_value = np.array(results_corr_p_value).mean()

# print them in columns
print("\nBinaryDice\tPearson Rank correlation\tP-value")
for i, (bd, corr,corr_p) in enumerate(zip(results_binary_dice, results_corr, results_corr_p_value)):
    print(f"{bd:.6f}\t{corr:.6f}\t{corr_p:.6f}")



print("\nResults binary dice: ",  results_binary_dice)
print("\nResults correlation: ",  results_corr)

print("\nMean binary dice: ", mean_binary_dice)
print("\nMean spearman rank correlation: ", mean_correlation)
print("\nMean p-value correlation: ", mean_p_value)





import matplotlib.pyplot as plt

# Combine results into a 2D array for plotting
data_to_plot = [
results_binary_dice,
results_corr
]

# Statistical testing
print("Results dice: ", results_binary_dice)

# Create boxplot
plt.figure(figsize=(4, 4))
plt.boxplot(data_to_plot, labels=["Binary Dice", "Rank Correlation"], patch_artist=True, boxprops=dict(facecolor='lightgrey', color='black'),
            medianprops=dict(color='black'))
plt.ylabel("Score", fontsize = 12)
plt.title(f"Spatial similarity: {TASKNAME}")
plt.grid(True, axis='y')
plt.ylim(0,1)
plt.yticks(np.arange(0,1.1,0.1), fontsize=11)
plt.tight_layout()
plt.savefig(f"boxplot_spatialsimilarity_optnirs_{TASKNAME}.png", dpi=600, bbox_inches='tight')
plt.show()



print("Finished.")




############################################################
# Sanity check masking
test = np.array([1,3,6,0,5,3])
print(test)
testmask = [True,False,True,False,False,False]
result = test * testmask
print("Masked result: " , result)

# Remove zeros from result
nonzero_values = result[result != 0]
print("Values without zeros:", nonzero_values)

############################################################
