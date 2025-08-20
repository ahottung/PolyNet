##########################################################################################
# Machine Environment Config

DEBUG_MODE = False
USE_CUDA = not DEBUG_MODE
CUDA_DEVICE_NUM = 0

##########################################################################################
# Path Config

import os
import sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "../../PolyNet")  # for src
sys.path.insert(0, "../..")  # for problem_def/utils

##########################################################################################
# Pytorch Config

import torch
torch.backends.cuda.matmul.allow_tf32 = False  # see https://dev-discuss.pytorch.org/t/pytorch-and-tensorfloat32/504
torch.backends.cuda.enable_flash_sdp(False)
torch.backends.cuda.enable_mem_efficient_sdp(False)
torch.backends.cuda.enable_math_sdp(True)

##########################################################################################
# import

import logging
from utils.utils import create_logger
from CVRPTWTester import CVRPTWTester as Tester

##########################################################################################
# parameters

env_params = {
    'problem_size': 150
}

model_params = {
    'embedding_dim': 128,
    'poly_embedding_dim': 256,
    'sqrt_embedding_dim': 128**(1/2),
    'encoder_layer_num': 6,
    'qkv_dim': 16,
    'head_num': 8,
    'logit_clipping': 10,
    'ff_hidden_dim': 512,
    'eval_type': 'argmax',
    'z_dim': 16,
    'use_fast_attention': True,
    'force_first_move': False
}


tester_params = {
    'use_cuda': USE_CUDA,
    'cuda_device_num': CUDA_DEVICE_NUM,
    'amp_inference': True,
    'model_load': {
        'path': '../../models/PolyNet/n100',  # directory path of pre-trained model and log files saved.
        'epoch': 170,  # epoch version of pre-trained model to load.
    },
    'test_episodes': 1000,
    'test_batch_size': 250,
    'augmentation_enable': True,
    'aug_factor': 8,
    'aug_batch_size': 250,
    'test_z_sample_size': 8 * 150,
    'EAS_params': {
        'enable': False,
        'iterations': 200,
        'lr':  0.001,
        'lambda': 0.01,
        'resample': True
    },
    'test_data_load': {
        'enable': True,
        'filename': '../../data/CVRPTW150_test_small_1T_seed1235_v2_c50_p2.pt'
    },
    'solution_max_length': None,  # for buffer length storing solution while using EAS
}
if tester_params['augmentation_enable']:
    tester_params['test_batch_size'] = tester_params['aug_batch_size']


logger_params = {
    'log_file': {
        'desc': 'test_cvrptw150_generalization',
        'filename': 'log.txt'
    }
}


##########################################################################################
# main

def main():
    if DEBUG_MODE:
        _set_debug_mode()

    create_logger(**logger_params)
    _print_config()

    tester = Tester(env_params=env_params,
                      model_params=model_params,
                      tester_params=tester_params)


    tester.run()


def _set_debug_mode():
    global tester_params
    tester_params['test_episodes'] = 10


def _print_config():
    logger = logging.getLogger('root')
    logger.info('DEBUG_MODE: {}'.format(DEBUG_MODE))
    logger.info('USE_CUDA: {}, CUDA_DEVICE_NUM: {}'.format(USE_CUDA, CUDA_DEVICE_NUM))
    [logger.info(g_key + "{}".format(globals()[g_key])) for g_key in globals().keys() if g_key.endswith('params')]



##########################################################################################

if __name__ == "__main__":
    main()
