input_path="/sharefiles4/denghaobo/datasets/Flickr1024/1/input"
mask_path="/sharefiles4/denghaobo/datasets/Flickr1024/1/mask_erode"
input_files=($(ls $input_path | sort -n))
mask_files=($(ls $mask_path | sort -n))
count=${#input_files[@]}
for ((i=0; i<${count}; i++));
do
    echo /sharefiles4/denghaobo/datasets/Flickr1024/1/input/${input_files[$i]} 
    echo /sharefiles4/denghaobo/datasets/Flickr1024/1/mask_erode/${mask_files[$i]}
    HF_ENDPOINT=https://hf-mirror.com python rectangling.py \
      --pic_path="/sharefiles4/denghaobo/datasets/Flickr1024/1/input/${input_files[$i]}" \
      --mask_path="/sharefiles4/denghaobo/datasets/Flickr1024/1/mask_erode/${mask_files[$i]}" \
      --file_name="${input_files[$i]}"
done

