"""HistoryLator: high-fidelity digitization and translation of handwritten memoirs.

The pipeline runs in numbered stages, each writing into data/NN_*/ so any stage
can be re-run without repeating the ones before it.

    0  capture    ingest camera originals, checksum, quality gate
    1  restore    channel selection, ruling suppression, flat-field, deskew
    2  layout     line segmentation, header masking, line crops
    3  htr        multi-engine transcription of line crops
    4  adjudicate alignment, consensus, normalization detection
    5  verify     human review of disputed lines
    6  train      fine-tune on the verified hand, then re-run 3-5
    7  compose    diplomatic and reading German texts
    8  translate  four-pass English translation
"""

__version__ = "0.1.0"
