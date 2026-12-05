"""How the MACE fine-tuning is set up. The run (RUN_DIR) and the round
(ROUND) come from scripts/settings.py. Edit here, not in the mace_ft
scripts. Each FT_NAME gets its own folder, so changing the weights and the
name gives a second run side by side with the first."""

import os

import settings                 # the mace_ft scripts put scripts/ on sys.path first

# always start from the original foundation model, not the pipeline's model
FT_FOUNDATION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             "models", settings.MODELS[settings.MODEL]["round0"]["file"])
# OMat24 replay for the OMAT-0 run: mace_ft/00_omat24_filter.py saves every config of
# the full OMat24 train set that passes the filter to FT_OMAT24_PASS (once, ~4 h);
# mace_ft/00_omat24_sample.py picks FT_OMAT24_KEEP of them at random into FT_OMAT24_FILE
FT_OMAT24_DIR = os.path.expandvars("$SCRATCH/omat24_full")    # the unpacked train files
FT_OMAT24_PASS = os.path.join("runs", "omat0", "replay", "omat24_pass.extxyz")
FT_OMAT24_FILE = os.path.join("runs", "omat0", "replay", "omat24_replay.extxyz")
FT_OMAT24_KEEP = 903            # None = all saved configs; 903 = the MP replay size of the MPA run
FT_REPLAY = "mp"    # "mp": MACE's MP file, filtered by 01_train.py; or the path of a
                                # filtered replay extxyz, which MACE reads whole (FT_OMAT24_FILE)
FT_SUBMIT = True              # False: write config.yaml + job.sh only (dry run)

# loss weights: stage one, then stage two (lower learning rate, more energy)
FT_ENERGY_WEIGHT = 1.0
FT_FORCES_WEIGHT = 10.0
FT_STAGE_TWO = False
FT_STAGE_TWO_ENERGY_WEIGHT = 10.0
FT_STAGE_TWO_FORCES_WEIGHT = 10.0

FT_EPOCHS = 80                  # each epoch also replays the MP structures
FT_STAGE_TWO_START = 40         # epoch at which stage two starts
FT_BATCH_SIZE = 4
FT_NUM_SAMPLES_PT = None        # MP replay size: None = every config that passes the filter;
                                # a number = that many (capped at the count when padding is off)
FT_PSEUDOLABEL_REPLAY = False   # relabel the replay with the foundation model
FT_FILTER_TYPE_PT = "combinations"     # none, combinations (only these elements),
                                       # exclusive (exactly these), inclusive (all of these + others)
FT_ATOMIC_NUMBERS = [1, 6, 8, 13, 14]  # H, C, O, Al, Si
FT_PADDING_PT = False           # False: never fill the replay with configs that fail the filter
FT_DTYPE = "float32"            # float64 is MACE's default, but these GPUs are slow
                                # in double precision; float32 is fine for training
FT_SEED = 123

FT_SLURM_TIME = "06:00:00"

CHECK_TARGET = "test"          # "test": the test set of the round before settings.ROUND. It has DFT
                               # values, so the spread of the models can be compared with the real error.
                               # "pool": the pool of settings.ROUND (dft/01), one job per reaction
CHECK_SUBMIT = True           # False: write job.sh only (dry run)
CHECK_SLURM_CORES = 4
CHECK_SLURM_MEMORY = "16G"
CHECK_SLURM_TIME = "02:00:00"  # the test set takes minutes; give a pool more time