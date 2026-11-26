#!/bin/bash
set -e  # stop if any command fails

echo "===== A1 =====" 
python -m trainingRNNs_torch.train --task mem --model rnn --alpha 0.0 --init smart_tanh --clipstyle nothing --nhid 50 --lr 0.01 --bs 20 --min_length 50 --max_length 200 --maxiters 50000 --ebs 10000 --cbs 1000 --checkFreq 20 --seed 52 --valid_seed 12345 --collectDiags --diagBins 60 --satThresh 0.05 --name A1_mem_rnn_tanh_noclip

echo "===== A2 =====" 
python -m trainingRNNs_torch.train --task mem --model rnn --alpha 0.0 --init smart_tanh --clipstyle rescale --cutoff 0.05 --nhid 50 --lr 0.01 --bs 20 --min_length 50 --max_length 200 --maxiters 50000 --ebs 10000 --cbs 1000 --checkFreq 20 --seed 52 --valid_seed 12345 --collectDiags --diagBins 60 --satThresh 0.05 --name A2_mem_rnn_tanh_clip005

echo "===== A3 =====" 
python -m trainingRNNs_torch.train --task mem --model rnn --alpha 0.0 --init smart_tanh --clipstyle rescale --cutoff 0.01 --nhid 50 --lr 0.01 --bs 20 --min_length 50 --max_length 200 --maxiters 30000 --ebs 10000 --cbs 1000 --checkFreq 20 --seed 52 --valid_seed 12345 --collectDiags --diagBins 60 --satThresh 0.05 --name A3_mem_rnn_tanh_clip001

echo "===== A4 =====" 
python -m trainingRNNs_torch.train --task mem --model gru --alpha 0.0 --init smart_tanh --clipstyle nothing --diagGates --nhid 50 --lr 0.01 --bs 20 --min_length 50 --max_length 200 --maxiters 30000 --ebs 10000 --cbs 1000 --checkFreq 20 --seed 52 --valid_seed 12345 --collectDiags --diagBins 60 --satThresh 0.05 --name A4_mem_gru_noclip

echo "===== A5 =====" 
python -m trainingRNNs_torch.train --task mem --model gru --alpha 0.0 --init smart_tanh --clipstyle rescale --cutoff 0.05 --diagGates --nhid 50 --lr 0.01 --bs 20 --min_length 50 --max_length 200 --maxiters 30000 --ebs 10000 --cbs 1000 --checkFreq 20 --seed 52 --valid_seed 12345 --collectDiags --diagBins 60 --satThresh 0.05 --name A5_mem_gru_clip005

echo "===== B1 =====" 
python -m trainingRNNs_torch.train --task mul --model rnn --alpha 0.0 --init smart_tanh --clipstyle nothing --nhid 50 --lr 0.01 --bs 20 --min_length 50 --max_length 200 --maxiters 50000 --ebs 10000 --cbs 1000 --checkFreq 20 --seed 52 --valid_seed 12345 --collectDiags --diagBins 60 --satThresh 0.05 --name B1_mul_rnn_tanh_noclip

echo "===== B2 =====" 
python -m trainingRNNs_torch.train --task mul --model gru --alpha 0.0 --init smart_tanh --clipstyle nothing --diagGates --nhid 50 --lr 0.01 --bs 20 --min_length 50 --max_length 200 --maxiters 50000 --ebs 10000 --cbs 1000 --checkFreq 20 --seed 52 --valid_seed 12345 --collectDiags --diagBins 60 --satThresh 0.05 --name B2_mul_gru_noclip

echo "===== ALL DONE — running plot script ====="
python plot_results.py