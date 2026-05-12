for i in {0..18}; do
  CUDA_VISIBLE_DEVICES=3 python design_testset.py $i --config ./configs/test/dit_codesign_single_20w_block12_revise.yml
done

# for i in {0..18}; do
#   CUDA_VISIBLE_DEVICES=0 python design_testset.py $i --config ./configs/test/dit_codesign_ablation_adaln_pair_aggregate_20w.yml
# done

# for i in {0..18}; do
#   CUDA_VISIBLE_DEVICES=0 python design_testset.py $i --config ./configs/test/dit_codesign_ablation_no_adaln_diffusion_time_20w.yml
# done

# for i in {12..18}; do
#   CUDA_VISIBLE_DEVICES=4 python design_testset.py $i --config ./configs/test/dit_codesign_single_20w_block12.yml
# done

