set terminal pngcairo size 1600,650 enhanced font 'Arial,10'
set output '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_cuda_tflops.png'
set datafile separator whitespace
set key outside right top font ',8'
set grid xtics ytics lc rgb '#dddddd'
set xlabel 'Requested batch size'
set xtics (1, 2, 4, 5, 6)
set multiplot layout 1,2
set title 'Measured denoise CUDA time'
set ylabel 'ms per measured burst'
plot '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_cuda.dat' using 1:2 with linespoints lw 2 dt 2 pt 5 lc rgb '#1f77b4' title 'base 512x512', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_cuda.dat' using 1:3 with linespoints lw 2 dt 1 pt 5 lc rgb '#1f77b4' title 'warm 512x512', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_cuda.dat' using 1:4 with linespoints lw 2 dt 2 pt 6 lc rgb '#ff7f0e' title 'base 768x768', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_cuda.dat' using 1:5 with linespoints lw 2 dt 1 pt 6 lc rgb '#ff7f0e' title 'warm 768x768', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_cuda.dat' using 1:6 with linespoints lw 2 dt 2 pt 7 lc rgb '#2ca02c' title 'base 1024x1024', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_cuda.dat' using 1:7 with linespoints lw 2 dt 1 pt 7 lc rgb '#2ca02c' title 'warm 1024x1024'
set title 'Derived Transformer+LoRA throughput'
set ylabel 'TFLOP/s'
plot '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_tflops.dat' using 1:2 with linespoints lw 2 dt 2 pt 5 lc rgb '#1f77b4' title 'base 512x512', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_tflops.dat' using 1:3 with linespoints lw 2 dt 1 pt 5 lc rgb '#1f77b4' title 'warm 512x512', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_tflops.dat' using 1:4 with linespoints lw 2 dt 2 pt 6 lc rgb '#ff7f0e' title 'base 768x768', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_tflops.dat' using 1:5 with linespoints lw 2 dt 1 pt 6 lc rgb '#ff7f0e' title 'warm 768x768', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_tflops.dat' using 1:6 with linespoints lw 2 dt 2 pt 7 lc rgb '#2ca02c' title 'base 1024x1024', '/home/hucc/cyn/vllm/edge_dit_lora_real/results/summary/lora_vs_base_resource_hardware_20260817_tflops.dat' using 1:7 with linespoints lw 2 dt 1 pt 7 lc rgb '#2ca02c' title 'warm 1024x1024'
unset multiplot
set output
