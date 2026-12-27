input_path="/root/autodl-tmp/FFE/input"
mask_path="/root/autodl-tmp/FFE/mask"
input_files=($(ls $input_path | sort -n))
mask_files=($(ls $mask_path | sort -n))
count=${#input_files[@]}
for ((i=0; i<${count}; i++));
do
    echo /root/autodl-tmp/FFE/input/${input_files[$i]}
    echo /root/autodl-tmp/FFE/mask/${mask_files[$i]}
    HF_ENDPOINT=https://hf-mirror.com python region_fill_tt_one.py \
      --pic_path="/root/autodl-tmp/FFE/input/${input_files[$i]}" \
      --mask_path="/root/autodl-tmp/FFE/mask/${mask_files[$i]}" \
      --file_name="ffe${input_files[$i]}"
done

input_path="/root/autodl-tmp/FFE/input"
mask_path="/root/autodl-tmp/FFE/mask"
input_files=($(ls $input_path | sort -n))
mask_files=($(ls $mask_path | sort -n))
count=${#input_files[@]}
for ((i=0; i<${count}; i++));
do
    echo /root/autodl-tmp/FFE/input/${input_files[$i]}
    echo /root/autodl-tmp/FFE/mask/${mask_files[$i]}
    HF_ENDPOINT=https://hf-mirror.com python region_fill_tt_one_withattn.py \
      --pic_path="/root/autodl-tmp/FFE/input/${input_files[$i]}" \
      --mask_path="/root/autodl-tmp/FFE/mask/${mask_files[$i]}" \
      --file_name="ffe${input_files[$i]}"
done
