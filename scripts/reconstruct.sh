export PYTHONPATH=$PYTHONPATH:$(pwd)

exp_name=$1
epoch=$2
data_id=$3

config=exps/${exp_name}/logs/config.yaml
checkpoint=exps/${exp_name}/checkpoints/epoch_${epoch}.pt
input1=data/latents/${exp_name}_${epoch}_${data_id}_linear1.pt
input2=data/latents/${exp_name}_${epoch}_${data_id}_linear2.pt
output1=data/reconstructs/${exp_name}_${epoch}_${data_id}_linear1.pt
output2=data/reconstructs/${exp_name}_${epoch}_${data_id}_linear2.pt



python core/inference.py \
    --config ${config} \
    --checkpoint ${checkpoint} \
    --mode reconstruct \
    --input ${input1} \
    --output ${output1}
echo ""
python core/inference.py \
    --config ${config} \
    --checkpoint ${checkpoint} \
    --mode reconstruct \
    --input ${input2} \
    --output ${output2}
echo ""
# bash scripts/compress.sh exp1 5000 01105
