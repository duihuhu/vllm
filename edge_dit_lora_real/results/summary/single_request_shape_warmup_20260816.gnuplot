set terminal pngcairo size 1900,950 enhanced font 'DejaVu Sans,18'
set output 'results/summary/single_request_shape_warmup_latency_20260816.png'
set style fill solid 0.80 border rgb '#333333'
set boxwidth 0.30
set grid ytics lc rgb '#dddddd'
set multiplot layout 1,2 margins 0.07,0.98,0.15,0.89 spacing 0.12,0
set title 'Shape-warmed single-request wall time'
set ylabel 'Mean latency (ms)'
set xtics ('Base-only' 1, 'Warm-LoRA' 2, 'GPU-Cold-LoRA' 3)
plot 'results/summary/single_request_shape_warmup_20260816_plot_data.dat' using ($1-0.17):3 with boxes lc rgb '#5B9BD5' title 'Request wall', \
     '' using ($1+0.17):6 with boxes lc rgb '#70AD47' title 'CUDA denoise', \
     '' using 1:3:4:5 with yerrorbars pt 7 ps 1.2 lc rgb '#1F4E79' title 'Wall min/max'
set title 'Cold request-path overhead'
set ylabel 'Mean latency (ms)'
set xtics ('Base-only' 1, 'Warm-LoRA' 2, 'GPU-Cold-LoRA' 3)
plot 'results/summary/single_request_shape_warmup_20260816_plot_data.dat' using 1:7 with boxes lc rgb '#ED7D31' title 'Wall - CUDA denoise', \
     '' using 1:7:(sprintf('%.1f ms',$7)) with labels center offset 0,0.7 notitle
unset multiplot
