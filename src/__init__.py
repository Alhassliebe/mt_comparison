import os

# Colab ships TensorFlow, and the protobuf version pinned by unbabel-comet breaks its import. transformers would
# import TensorFlow as soon as COMET loads it, so we tell transformers to use PyTorch only (nothing here uses TF).
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")
