video_path=$1
query=$2
model_path=$3
echo ${video_path}
echo ${query}
echo ${model_path}
PYTHONPATH=$PYTHONPATH:. python FlashVTG/inference_video.py \
--video_path ${video_path} \
--query ${query} \
--model_path ${model_path} \
${@:4}