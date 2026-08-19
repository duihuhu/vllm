set terminal pngcairo size 1800,950 enhanced font 'DejaVu Sans,18'
set output 'results/summary/claim2_lora_loading_latency_evidence_20260816.png'
set style fill solid 0.78 border rgb '#333333'
set boxwidth 0.68
set grid ytics lc rgb '#dddddd'
set xtics rotate by -12
set multiplot layout 1,2 margins 0.08,0.98,0.16,0.88 spacing 0.12,0
set title 'TP2DP2 Warm/Cold Burst Latency'
set ylabel '32-request burst (s)'
plot 'results/summary/claim2_lora_loading_plot_data_20260816.dat' using 1:3:xtic(2) with boxes lc rgb '#ED7D31' notitle, '' using 1:3:(sprintf('%.3f',$3)) with labels center offset 0,0.7 notitle
set title 'TP2DP2 Warm/Cold Throughput'
set ylabel 'image/s'
plot 'results/summary/claim2_lora_loading_plot_data_20260816.dat' using 1:4:xtic(2) with boxes lc rgb '#5B9BD5' notitle, '' using 1:4:(sprintf('%.5f',$4)) with labels center offset 0,0.7 notitle
unset multiplot
