import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
from PIL import Image
import os
from param import parse_args
from model.load_model import load_qwen_vl_model


args = parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model, processor = load_qwen_vl_model(args)





create_multimodal_dataloader()







