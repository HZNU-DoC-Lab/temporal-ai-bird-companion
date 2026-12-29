"""One frozen causal temporal convolutional model; no recurrent connections."""
from pathlib import Path
import json,math
import torch
from torch import nn
import torch.nn.functional as F
SPEC=json.loads(Path(__file__).with_name('design.json').read_text())

class CausalTCN(nn.Module):
 def __init__(self,input_size=1):
  super().__init__()
  if input_size!=1:raise ValueError('Only original primary one-channel input authorized')
  c=SPEC['channels'];self.input=nn.Conv1d(1,c,1)
  self.blocks=nn.ModuleList([nn.Conv1d(c,c,SPEC['kernel_size'],dilation=d) for d in SPEC['dilations']])
  self.readout=nn.Linear(c,1);self.receptive_field=SPEC['receptive_field_steps']
 def forward(self,x):
  if x.ndim!=3 or x.shape[-1]!=1:raise ValueError('Expected batch,time,one input channel')
  if x.shape[1]>self.receptive_field:raise ValueError('Actual trial exceeds frozen receptive field;no silent truncation')
  h=self.input(x.transpose(1,2))
  for d,layer in zip(SPEC['dilations'],self.blocks):
   h=(h+torch.tanh(layer(F.pad(h,((SPEC['kernel_size']-1)*d,0)))))/math.sqrt(2)
  states=h.transpose(1,2)
  return torch.sigmoid(self.readout(states)).squeeze(-1),states

def build_model(architecture,*,input_size=1,**unused):
 if architecture!='tcn':raise ValueError('This independently versioned implementation is TCN-only')
 return CausalTCN(input_size)

def parameter_count():
 return sum(p.numel() for p in CausalTCN().parameters())
