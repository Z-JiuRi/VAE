# 获取/home/zxd/zxd/Huawei/datasets/diffusion/raw/conditions/下所有文件的名称
data_ids=( $(ls /home/zxd/zxd/Huawei/datasets/diffusion/raw/conditions/) )

# 去掉文件扩展名
data_ids=( ${data_ids[@]%.*} )

for data_id in ${data_ids[@]}
do
    echo "Processing ${data_id}"
    bash scripts/inference.sh exp9 10000 ${data_id}
done
