"""Read BrainVoyager vmr and VTCs and export nifti. From BvBabel: https://github.com/ofgulban/bvbabel"""

import os
import numpy as np
import nibabel as nb
import bvbabel

# VMRs

for participant in range(5,21):
     FILE = rf"C:\Users\P70062819\Documents\BrainVoyager\Data OPTCLA 2 MNI\VMRs\P{participant:02}_MPRage_IIHC_MNI.vmr"

     # =============================================================================
     # Load vmr
     header, data = bvbabel.vmr.read_vmr(FILE)

     # Prepare nifti
     basename = FILE.split(os.extsep, 1)[0]
     outname = "{}_bvbabel.nii.gz".format(basename)
     nii = nb.Nifti1Image(data, affine=np.eye(4))

     # # (Optional) Insert vmr voxel dimensions
     # nii.header["pixdim"][1] = header["VoxelSizeX"]
     # nii.header["pixdim"][2] = header["VoxelSizeY"]
     # nii.header["pixdim"][3] = header["VoxelSizeZ"]

     # Save
     nb.save(nii, outname)


# VTCs


for participant in range(5,21):
    """Read BrainVoyager VTC and export NIfTI."""

    for run in range(1,8):

        FILE = rf"C:\Users\P70062819\Documents\BrainVoyager\Data OPTCLA 2 MNI\VTCs\P{participant:02}_S01_0{run}_localizer{run}_SCCTBL_3DMCTS_THPGLMF4c_256_trilin_3x1.0_MNI.vtc"

        # =============================================================================
        # Load vtc
        header, data = bvbabel.vtc.read_vtc(FILE, rearrange_data_axes=False)

        # See header information
        print(header)

        # Transpose axes
        data = np.transpose(data, [0, 2, 1, 3])
        # Flip axes
        data = data[::-1, ::-1, ::-1, :]

        # Export nifti
        basename = FILE.split(os.extsep, 1)[0]
        outname = "{}_bvbabel.nii.gz".format(basename)

        # Create affine
        affine = np.eye(4) * header["VTC resolution relative to VMR (1, 2, or 3)"]

        # -----------------------------------------------------------------------------
        # (Optional) Insert translation values when necessary
        # NOTE: These need to be figured out for each necessary transpose and flip
        # -----------------------------------------------------------------------------
        # TARGET_VMR_DIMENSION = 256 # Often 256, but can also be an integer multiple
        # affine[1, 3] = TARGET_VMR_DIMENSION - header["XEnd"] + 1.5
        # affine[2, 3] = TARGET_VMR_DIMENSION - header["YEnd"] + 1.5
        # affine[0, 3] = TARGET_VMR_DIMENSION - header["ZEnd"] + 1.5

        # -----------------------------------------------------------------------------
        # Save
        img = nb.Nifti1Image(data, affine=affine)
        nb.save(img, outname)



print("Finished.")