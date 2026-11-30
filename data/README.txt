SNOWED

--------------------------------------------------------------------------------
Version 2

Sentinel 2 Level-2A samples have been added. Level-1C samples have been renamed
to 'sample_1C.npy' and Level-2A samples can be found in 'sample_2A.npy' files.

A new field has been added to the dictionary in metadata.pkl:
'sentinel_level_1C_product_identifier' which contains the product identifier of
the Sentinel 2 Level-1C tile used to create the sample.

--------------------------------------------------------------------------------
Version 1

The samples can be found in sub-directories of the SNOWED directory. Each of
these subdirectories contains data of one sample in the following files.

- sample.npy: NumPy array containing all the 13 Sentinel bands (Level-1C)
    rescaled to 10 m

- label.npy: NumPy array containing the sea/land segmentation mask (1 is water,
    0 is land)

- scene_classification.npy: NumPy array containing the Sentinel-2 Level-2A scene
    classification mask

- metadata.pkl: Python dictionary containing metadata:
    - PEPS_CNES_identifier: PEPS CNES identifier of the Sentinel tile
    - sentinel_date: acquisition date os the Sentinel tile
    - offset: x, y offset of the sample in the Sentinel tile
    - shoreline_paths: list of NumPy arrays of NOAA CUSP shoreline paths used
        for labelling the sample
    - shoreline_paths_dates: dates of the NOAA CUSP shoreline paths


The file visualization_example.py contains a Python example code that shows how
to load and visualize SNOWED data.
