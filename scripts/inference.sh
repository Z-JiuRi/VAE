export PYTHONPATH=$PYTHONPATH:$(pwd)

exp_name=$1
epoch=$2
data_id=$3

config=exps/${exp_name}/logs/config.yaml
checkpoint=exps/${exp_name}/checkpoints/epoch_${epoch}.pt
input1=../datasets/ae/params/${data_id}_linear1.pth
input2=../datasets/ae/params/${data_id}_linear2.pth
output1=data/latents/${data_id}_linear1.pt
output2=data/latents/${data_id}_linear2.pt



python core/inference.py \
    --config ${config} \
    --checkpoint ${checkpoint} \
    --mode compress \
    --input ${input1} \
    --output ${output1}
echo ""
# python core/inference.py \
#     --config ${config} \
#     --checkpoint ${checkpoint} \
#     --mode reconstruct \
#     --input data/latents/${output1} \
#     --output ${output1}
# echo ""
python core/inference.py \
    --config ${config} \
    --checkpoint ${checkpoint} \
    --mode compress \
    --input ${input2} \
    --output ${output2}
echo ""
# python core/inference.py \
#     --config ${config} \
#     --checkpoint ${checkpoint} \
#     --mode reconstruct \
#     --input data/latents/${output2} \
#     --output ${output2}
# echo ""

# bash scripts/inference.sh exp1 5000 01105
