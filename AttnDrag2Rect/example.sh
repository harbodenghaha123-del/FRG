echo /root/autodl-tmp/Flickr1024/1/input/001.png
echo /root/autodl-tmp/Flickr1024/1/mask_erode/001.png
HF_ENDPOINT=https://hf-mirror.com python region_fill_tt.py \
      --pic_path="/root/autodl-tmp/Flickr1024/1/input/001.png" \
      --mask_path="/root/autodl-tmp/Flickr1024/1/mask_erode/001.png" \
      --file_name="001.png"