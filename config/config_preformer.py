from utils.ordered_easydict import OrderedEasyDict as edict

__C = edict()
cfg = __C
__C.GLOBAL = edict()
__C.GLOBAL.AUGMENT = True
__C.GLOBAL.BATCH_SZIE = 16
__C.GLOBAL.SIZE = (256, 256)
__C.GLOBAL.EPOCHS = 50
__C.GLOBAL.LR = 1e-4
__C.GLOBAL.MOMENTUM = 0.9
__C.GLOBAL.WEIGHT_DECAY = 5e-4
__C.GLOBAL.POWER = 0.9
__C.GLOBAL.LOSS = 'Dice'
__C.GLOBAL.TRAIN_RULE = 'None'

__C.ERA5 = edict()
__C.ERA5.NUM_CLASS = 1
__C.ERA5.IN_LEN = 6
__C.ERA5.OUT_LEN = 6
__C.ERA5.SF = 5


__C.MODEL = edict()
# __C.MODEL.NAME = 'dual_model_30var_pre_round_rra'
__C.MODEL.NAME = 'simvp_30var_6in_6out_b16_rra_prelog'
__C.MODEL.MISSION = 'cls'

__C.GLOBAL.MODEL_SAVE_DIR = 'experiments' + '/' + __C.MODEL.NAME + '' + "_" + str(__C.GLOBAL.LR)

assert __C.GLOBAL.MODEL_SAVE_DIR is not None

