import copy
import os
import bvbabel
import numpy as np



TASK = "MD"

# LEAVE-ONE-OUT-CROSS VALIDATION (making the probability maps)
# =============================================================================
# Load smp
FILE = "C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/" + TASK + "/MTC_GLM_Aligned_AllSubjects_RH_" + TASK + ".smp"

leave_one_out_smps = []
for participant_to_leave_out in range(16):
    header, data_smp = bvbabel.smp.read_smp(FILE)

    # First make 16 separate SMP files of 15 participants each (leaving one out every time)
    #pprint(header)
    print(data_smp.shape)        # (number_of_maps, number_of_vertices)

    # Transpose to shape (vertices, maps)
    data = data_smp.T
    print("Starting leaveoneout...")

    leaveoneout = data[participant_to_leave_out,:] # first participant
    rest = data[np.arange(data.shape[0]) != participant_to_leave_out, :]
    print("Shape of rest: " ,rest.shape)

    # Use a deep copy of header to avoid modifying the original
    header_copy = copy.deepcopy(header)
    del header_copy["Map"][participant_to_leave_out]
    header_copy["Nr maps"] = rest.shape[0]
    print("HEADER COPY:", header_copy)

    print("Nr maps =", header_copy["Nr maps"])
    print("len(Map) =", len(header_copy["Map"]))
    print("rest.T shape =", rest.T.shape)

    # Save SMP of rest of maps
    basename = FILE.split(os.extsep, 1)[0]
    outname = f"{basename}_excl_P{participant_to_leave_out + 5}.smp"
    print("Saving to:", outname)

    bvbabel.smp.write_smp(outname, header_copy, rest.T)
    print("New SMP saved.\n")

    ######################################################################
    # Create probability map from rest data
    # Step 1: Create binary maps using Threshold min
    binary_maps = []

    for i, participant_map in enumerate(rest):  # loop over 15 remaining participants
        threshold = header_copy["Map"][i]["Threshold min"]
        binary = participant_map > threshold  # binary mask: 1 if significant
        binary_maps.append(binary)

    binary_maps = np.array(binary_maps)  # shape: (15, n_vertices)

    # Step 2: Compute probabilistic map
    probability_map = binary_maps.mean(axis=0) * 100 # proportion significant at each vertex (in %)

    # (Optional) Save probability map as text or image
    print(f"Probability map (min={probability_map.min():.2f}, max={probability_map.max():.2f})")
    print(probability_map)

    # Optional: store for later analysis/averaging
    leave_one_out_smps.append(probability_map)

    ############################################################
# Save SMP of rest of maps
print("size leave_one_out_smps: ", leave_one_out_smps)
# leave_one_out_smps = [prob_map1, prob_map2, ..., prob_map16]
prob_array = np.array(leave_one_out_smps)  # shape: (16, 40962)
prob_array_T = prob_array.T  # shape: (40962, 16) for SMP
print("SIze prob array: " , prob_array_T.size)

# Load a clean original header to base this on
header, _ = bvbabel.smp.read_smp("C:/Users/P70062819/Documents/BrainVoyager/Data OPTCLA 2 MNI/Home/Bvbabel/probmap_template_leaveoneout.SMP")

header["NrOfMaps"] = 16

basename = FILE.split(os.extsep, 1)[0]
outname = f"{basename}_probabilistic_maps_leaveoneout_py.smp"
print("Saving to:", outname)
bvbabel.smp.write_smp(outname, header, prob_array_T)
print("New SMP saved.\n")