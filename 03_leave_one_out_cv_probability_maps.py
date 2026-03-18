""" LEAVE-ONE-OUT-CROSS VALIDATION (loading the probability maps and testing spatial similarity)"""
import bvbabel
import numpy as np
from scipy.spatial.distance import dice
from scipy.stats import spearmanr


TASK = "SN"


# LEAVE-ONE-OUT-CROSS VALIDATION (loading the probability maps and testing spatial similarity)
# =============================================================================

# Get left out participant
FILE_SINGLE_GLMS_LH = "C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/" + TASK + "/MTC_GLM_Aligned_AllSubjects_LH_" + TASK + ".smp"
FILE_SINGLE_GLMS_RH = "C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/" + TASK + "/MTC_GLM_Aligned_AllSubjects_RH_" + TASK + ".smp"

results_continuous_dice = []
results_binary_dice = []
results_corr = []
results_corr_p_value = []

for participant_to_leave_out in range(16):
    header_LH, data_LH = bvbabel.smp.read_smp(FILE_SINGLE_GLMS_LH)
    header_RH, data_RH = bvbabel.smp.read_smp(FILE_SINGLE_GLMS_RH)

    # First make 16 separate SMP files of 15 participants each (leaving one out every time)
    #pprint(header)D
    data_LH = data_LH.T
    data_RH = data_RH.T
    leaveoneout_LH = data_LH[participant_to_leave_out, :]  #  participant to leave out
    leaveoneout_RH = data_RH[participant_to_leave_out, :]  #  participant to leave out
    leaveoneout_combined = np.concatenate((leaveoneout_LH,leaveoneout_RH))
    #print("Leaveoneout combined: ", leaveoneout_combined.shape)


    # Get the probability map containing the rest of the particpants
    FILE_PROBABILISTIC_MAPS_LH = "C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/" + TASK + "/MTC_GLM_Aligned_AllSubjects_LH_" + TASK + "_probabilistic_maps_leaveoneout_py.smp"
    FILE_PROBABILISTIC_MAPS_RH = "C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/" + TASK + "/MTC_GLM_Aligned_AllSubjects_RH_" + TASK + "_probabilistic_maps_leaveoneout_py.smp"

    header_LH_probmap, data_probmap_LH = bvbabel.smp.read_smp(FILE_PROBABILISTIC_MAPS_LH)
    header_RH_probmap, data_probmap_RH = bvbabel.smp.read_smp(FILE_PROBABILISTIC_MAPS_RH)
    data_probmap_LH = data_probmap_LH.T
    data_probmap_RH = data_probmap_RH.T
    rest_LH = data_probmap_LH[participant_to_leave_out, :]
    rest_RH = data_probmap_RH[participant_to_leave_out, :]
    rest_combined = np.concatenate((rest_LH,rest_RH))
    #print("Leaveoneout_combined: ", leaveoneout_combined.size , ", restofdata_combined: ", rest_combined.size)



# Calculate continous dice coefficient and correlation
    result_binary_dice = dice(leaveoneout_combined>0,rest_combined>0) # Maps have to be binary
    result_corr,p = spearmanr(leaveoneout_combined,rest_combined)
   # print(result_dice)
    #print(result_corr)

    results_binary_dice.append(result_binary_dice)
    results_corr.append(result_corr)
    results_corr_p_value.append(p)

mean_binary_dice = np.array(results_binary_dice).mean()
mean_correlation = np.array(results_corr).mean()
mean_p_value = np.array(results_corr_p_value).mean()

# print them in columns
print("\tBinaryDice\tPearson Rank correlation")
for i, (bd, corr) in enumerate(zip(results_binary_dice, results_corr)):
    print(f"{bd:.6f}\t{corr:.6f}")


print("\nResults continous dice: ",  results_continuous_dice)
print("\nResults binary dice: ",  results_binary_dice)
print("\nResults correlation: ",  results_corr)
print("\nMean binary dice: ", mean_binary_dice)
print("\nMean spearman rankcorrelation: ", mean_correlation)
print("\nMean p-value correlation: ", mean_p_value)

import matplotlib.pyplot as plt

# Combine results into a 2D array for plotting
data_to_plot = [
    results_binary_dice,
    results_corr
]

# Create boxplot
plt.figure(figsize=(8, 6))
plt.boxplot(data_to_plot, labels=["Binary Dice", "Rank Correlation"])
plt.ylabel("Score")
plt.title("Leave-One-Out Spatial Similarity")
plt.grid(True, axis='y')
plt.tight_layout()
#plt.show()



print("Finished.")
