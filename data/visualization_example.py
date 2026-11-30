# This is an example that shows how to load and visualize SNOWED data.

import os
import pickle

import numpy as np
import matplotlib.pyplot as plt

snowed_dir = 'SNOWED'

for sample_id in os.listdir(snowed_dir):
    sample_dir = os.path.join(snowed_dir, sample_id)

    # load all metadata
    with open(os.path.join(sample_dir, 'metadata.pkl'), 'rb') as f:
        metadata = pickle.load(f)

        PEPS_CNES_identifier = metadata['PEPS_CNES_identifier']
        product_identifier = metadata['sentinel_level_1C_product_identifier']
        sentinel_date = metadata['sentinel_date']
        offset = metadata['offset']
        shoreline_paths = metadata['shoreline_paths']
        shoreline_paths_dates = metadata['shoreline_paths_dates']

    # load 1C and 2A samples, label and Sentinel-2 Level-2A scene classification
    sample_1C = np.load(os.path.join(sample_dir, 'sample_1C.npy'))
    sample_2A = np.load(os.path.join(sample_dir, 'sample_2A.npy'))
    label = np.load(os.path.join(sample_dir, 'label.npy'))
    scl = np.load(os.path.join(sample_dir, 'scene_classification.npy'))

    # visualize sample
    gain = 3.33
    tci_1C = sample_1C[..., 3:0:-1] / 10000 * gain
    tci_1C = np.clip(tci_1C, 0, 1)

    tci_2A = sample_2A[..., 3:0:-1] / 10000 * gain
    tci_2A = np.clip(tci_2A, 0, 1)

    plt.subplot(1, 3, 1)
    plt.imshow(tci_1C)
    for path in shoreline_paths:
        plt.plot(path[:, 0], path[:, 1], 'r')
    plt.axis('off')
    plt.xlim(0, tci_1C.shape[0])
    plt.ylim(0, tci_1C.shape[0])
    plt.title('Sample {} 1C'.format(sample_id))

    plt.subplot(1, 3, 2)
    plt.imshow(tci_2A)
    for path in shoreline_paths:
        plt.plot(path[:, 0], path[:, 1], 'r')
    plt.axis('off')
    plt.xlim(0, tci_2A.shape[0])
    plt.ylim(0, tci_2A.shape[0])
    plt.title('Sample {} 2A'.format(sample_id))

    plt.subplot(1, 3, 3)
    plt.imshow(np.flipud(label))
    plt.axis('off')
    plt.title('Label {}'.format(sample_id))

    plt.show()
