# Consolidated SpMV & Conjugate Gradient Results (RTX 5060 Ti, 448 GB/s Peak)

## 1. Full SpMV Benchmark & Hardware Counter Table

| Matrix | Pattern | Alg | Cold (us) | Batch (us) | Cold GFLOP/s | Batch GFLOP/s | Alg BW (GB/s) | NCU DRAM % | NCU DRAM (MB) | Warp Eff % | CG Solve (ms) | CG vs ALG1 | CG vs ALG2 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cant | even-long (SPD) | CSR_ALG1 | 145.5 | 125.4 | 55.10 | 63.92 | 339.2 | 80.1% | 49.75 | 97.6% | 352.83 | 1.000x | 1.051x |
| cant | even-long (SPD) | CSR_ALG2 | 139.6 | 128.3 | 57.41 | 62.47 | 353.4 | 81.8% | 49.51 | 93.2% | 370.89 | 0.951x | 1.000x |
| cant | even-long (SPD) | CSR_Scalar | 383.5 | 237.8 | 20.90 | 33.71 | 128.6 | 42.1% | 51.33 | 83.5% | 613.51 | 0.575x | 0.605x |
| cant | even-long (SPD) | CSR_Vector | 161.6 | 126.3 | 49.59 | 63.44 | 305.3 | 85.6% | 50.87 | 88.3% | 359.36 | 0.982x | 1.032x |
| cant | even-long (SPD) | ELL | 184.2 | 159.3 | 43.52 | 50.33 | 267.9 | 73.5% | 54.07 | 88.3% | 442.32 | 0.798x | 0.839x |
| cant | even-long (SPD) | SELL_C_Sigma | 169.3 | 144.8 | 47.33 | 55.34 | 291.3 | 75.5% | 50.67 | 99.7% | 394.74 | 0.894x | 0.940x |
| cant | even-long (SPD) | Merge_CSR | 228.8 | 196.5 | 35.04 | 40.79 | 215.7 | 52.6% | 49.92 | 69.5% | 509.39 | 0.693x | 0.728x |
| consph | even-long (SPD) | CSR_ALG1 | 205.0 | 181.2 | 58.64 | 66.33 | 360.0 | 82.8% | 74.09 | 97.6% | 658.14 | 1.000x | 1.016x |
| consph | even-long (SPD) | CSR_ALG2 | 197.6 | 184.7 | 60.83 | 65.09 | 373.4 | 84.2% | 74.37 | 94.1% | 668.39 | 0.985x | 1.000x |
| consph | even-long (SPD) | CSR_Scalar | 567.4 | 441.9 | 21.19 | 27.20 | 130.1 | 39.6% | 74.55 | 84.1% | 1444.13 | 0.456x | 0.463x |
| consph | even-long (SPD) | CSR_Vector | 226.8 | 185.5 | 53.00 | 64.80 | 325.3 | 87.2% | 73.51 | 88.1% | 687.82 | 0.957x | 0.972x |
| consph | even-long (SPD) | ELL | 238.7 | 193.7 | 50.36 | 62.06 | 309.2 | 91.3% | 82.52 | 93.2% | 726.79 | 0.906x | 0.920x |
| consph | even-long (SPD) | SELL_C_Sigma | 232.6 | 192.8 | 51.68 | 62.36 | 317.2 | 86.6% | 73.48 | 99.6% | 698.31 | 0.942x | 0.957x |
| consph | even-long (SPD) | Merge_CSR | 313.7 | 285.3 | 38.32 | 42.14 | 235.2 | 54.2% | 73.84 | 69.1% | 975.84 | 0.674x | 0.685x |
| FEM_3D_thermal2 | even-short (SPD) | CSR_ALG1 | 133.8 | 111.1 | 52.17 | 62.83 | 335.1 | 78.7% | 44.32 | 97.8% | 54.75 | 1.000x | 1.016x |
| FEM_3D_thermal2 | even-short (SPD) | CSR_ALG2 | 127.4 | 113.5 | 54.77 | 61.49 | 351.8 | 83.0% | 44.44 | 98.3% | 55.62 | 0.984x | 1.000x |
| FEM_3D_thermal2 | even-short (SPD) | CSR_Scalar | 182.5 | 135.5 | 38.23 | 51.49 | 245.6 | 80.9% | 49.20 | 86.7% | 59.91 | 0.914x | 0.928x |
| FEM_3D_thermal2 | even-short (SPD) | CSR_Vector | 205.8 | 181.3 | 33.91 | 38.49 | 217.8 | 49.2% | 44.12 | 82.1% | 75.78 | 0.722x | 0.734x |
| FEM_3D_thermal2 | even-short (SPD) | ELL | 137.0 | 122.5 | 50.94 | 56.98 | 327.2 | 93.0% | 48.75 | 88.5% | 58.79 | 0.931x | 0.946x |
| FEM_3D_thermal2 | even-short (SPD) | SELL_C_Sigma | 137.7 | 112.8 | 50.69 | 61.86 | 325.6 | 88.3% | 43.72 | 99.8% | 54.45 | 1.005x | 1.021x |
| FEM_3D_thermal2 | even-short (SPD) | Merge_CSR | 220.2 | 189.5 | 31.69 | 36.83 | 203.6 | 48.2% | 44.07 | 66.1% | 81.93 | 0.668x | 0.679x |
| parabolic_fem | even-short (SPD) | CSR_ALG1 | 168.7 | 127.7 | 43.57 | 57.54 | 323.8 | 76.3% | 52.04 | 98.5% | 275.64 | 1.000x | 0.966x |
| parabolic_fem | even-short (SPD) | CSR_ALG2 | 150.8 | 140.4 | 48.74 | 52.35 | 362.2 | 86.1% | 52.21 | 99.0% | 266.33 | 1.035x | 1.000x |
| parabolic_fem | even-short (SPD) | CSR_Scalar | 168.2 | 132.7 | 43.71 | 55.39 | 324.8 | 88.4% | 52.50 | 100.0% | 291.50 | 0.946x | 0.914x |
| parabolic_fem | even-short (SPD) | CSR_Vector | 616.7 | 612.3 | 11.92 | 12.00 | 88.6 | 17.1% | 52.62 | 61.3% | 956.37 | 0.288x | 0.278x |
| parabolic_fem | even-short (SPD) | ELL | 156.9 | 115.6 | 46.84 | 63.57 | 348.1 | 93.7% | 50.23 | 100.0% | 272.89 | 1.010x | 0.976x |
| parabolic_fem | even-short (SPD) | SELL_C_Sigma | 159.4 | 124.9 | 46.11 | 58.82 | 342.6 | 92.6% | 52.59 | 100.0% | 288.73 | 0.955x | 0.922x |
| parabolic_fem | even-short (SPD) | Merge_CSR | 223.1 | 191.3 | 32.94 | 38.42 | 244.8 | 57.7% | 53.29 | 76.9% | 387.30 | 0.712x | 0.688x |
| thermal2 | even-short (SPD) | CSR_ALG1 | 360.5 | 297.8 | 47.60 | 57.62 | 353.7 | 76.7% | 119.94 | 98.5% | 744.67 | 1.000x | 0.958x |
| thermal2 | even-short (SPD) | CSR_ALG2 | 340.4 | 288.4 | 50.41 | 59.51 | 374.6 | 89.3% | 120.26 | 99.0% | 713.08 | 1.044x | 1.000x |
| thermal2 | even-short (SPD) | CSR_Scalar | 354.6 | 320.7 | 48.39 | 53.51 | 359.6 | 89.9% | 129.16 | 59.5% | 749.84 | 0.993x | 0.951x |
| thermal2 | even-short (SPD) | CSR_Vector | 1423.4 | 1425.3 | 12.06 | 12.04 | 89.6 | 19.3% | 138.40 | 61.3% | 2447.27 | 0.304x | 0.291x |
| thermal2 | even-short (SPD) | ELL | 383.2 | 349.6 | 44.78 | 49.08 | 332.8 | 93.5% | 141.69 | 84.4% | 788.62 | 0.944x | 0.904x |
| thermal2 | even-short (SPD) | SELL_C_Sigma | 351.5 | 310.8 | 48.83 | 55.22 | 362.8 | 93.8% | 127.62 | 99.8% | 735.88 | 1.012x | 0.969x |
| thermal2 | even-short (SPD) | Merge_CSR | 551.6 | 522.2 | 31.11 | 32.86 | 231.2 | 53.7% | 131.07 | 67.5% | 1086.19 | 0.686x | 0.656x |
| rma10 | moderate | CSR_ALG1 | 96.4 | 78.5 | 49.25 | 60.45 | 305.2 | 73.9% | 29.31 | 97.6% | — | — | — |
| rma10 | moderate | CSR_ALG2 | 92.9 | 82.1 | 51.08 | 57.81 | 316.6 | 77.0% | 29.38 | 94.2% | — | — | — |
| rma10 | moderate | CSR_Scalar | 204.9 | 72.0 | 23.17 | 65.95 | 143.6 | 42.2% | 29.11 | 62.5% | — | — | — |
| rma10 | moderate | CSR_Vector | 106.3 | 66.5 | 44.68 | 71.36 | 276.9 | 73.8% | 29.06 | 85.0% | — | — | — |
| rma10 | moderate | ELL | 153.2 | 120.4 | 30.98 | 39.43 | 192.0 | 65.8% | 36.16 | 67.2% | — | — | — |
| rma10 | moderate | SELL_C_Sigma | 143.0 | 42.1 | 33.19 | 112.77 | 205.7 | 53.0% | 29.12 | 99.3% | — | — | — |
| rma10 | moderate | Merge_CSR | 149.6 | 104.0 | 31.74 | 45.64 | 196.7 | 48.3% | 29.31 | 69.6% | — | — | — |
| scircuit | uneven | CSR_ALG1 | 62.5 | 39.7 | 30.70 | 48.36 | 239.0 | 62.3% | 13.69 | 98.3% | — | — | — |
| scircuit | uneven | CSR_ALG2 | 52.7 | 38.0 | 36.43 | 50.45 | 283.5 | 70.9% | 13.72 | 98.8% | — | — | — |
| scircuit | uneven | CSR_Scalar | 74.7 | 34.1 | 25.67 | 56.25 | 199.8 | 46.0% | 13.57 | 45.9% | — | — | — |
| scircuit | uneven | CSR_Vector | 206.4 | 196.6 | 9.29 | 9.75 | 72.3 | 13.4% | 13.57 | 59.5% | — | — | — |
| scircuit | uneven | ELL | 275.6 | 131.9 | 6.96 | 14.54 | 54.2 | 17.1% | 19.70 | 48.3% | — | — | — |
| scircuit | uneven | SELL_C_Sigma | 254.1 | 98.3 | 7.55 | 19.50 | 58.7 | 12.5% | 13.79 | 94.2% | — | — | — |
| scircuit | uneven | Merge_CSR | 85.1 | 56.1 | 22.53 | 34.19 | 175.3 | 40.3% | 13.63 | 66.8% | — | — | — |
| web-Google | uneven | CSR_ALG1 | 319.0 | 253.1 | 32.00 | 40.34 | 249.5 | 55.3% | 74.60 | 98.2% | — | — | — |
| web-Google | uneven | CSR_ALG2 | 317.8 | 233.3 | 32.13 | 43.76 | 250.5 | 57.4% | 74.89 | 98.7% | — | — | — |
| web-Google | uneven | CSR_Scalar | 296.4 | 224.2 | 34.45 | 45.54 | 268.5 | 62.8% | 77.28 | 27.6% | — | — | — |
| web-Google | uneven | CSR_Vector | 1043.3 | 1022.2 | 9.79 | 9.99 | 76.3 | 14.9% | 77.34 | 64.6% | — | — | — |
| web-Google | uneven | ELL | 674.9 | 594.4 | 15.13 | 17.18 | 117.9 | 58.9% | 165.89 | 30.6% | — | — | — |
| web-Google | uneven | SELL_C_Sigma | 479.3 | 413.8 | 21.30 | 24.68 | 166.0 | 39.0% | 78.58 | 91.7% | — | — | — |
| web-Google | uneven | Merge_CSR | 440.1 | 348.9 | 23.20 | 29.26 | 180.8 | 41.8% | 77.70 | 64.8% | — | — | — |
| webbase-1M | uneven (hub) | CSR_ALG1 | 169.7 | 112.6 | 36.60 | 55.18 | 337.5 | 83.8% | 50.06 | 98.4% | — | — | — |
| webbase-1M | uneven (hub) | CSR_ALG2 | 160.1 | 106.7 | 38.79 | 58.23 | 357.7 | 89.0% | 50.18 | 98.7% | — | — | — |
| webbase-1M | uneven (hub) | CSR_Scalar | 579.4 | 530.6 | 10.72 | 11.70 | 98.8 | 21.5% | 53.64 | 53.4% | — | — | — |
| webbase-1M | uneven (hub) | CSR_Vector | 1176.1 | 1164.8 | 5.28 | 5.33 | 48.7 | 9.5% | 56.13 | 55.9% | — | — | — |
| webbase-1M | uneven (hub) | ELL | OOM | OOM | — | — | — | — | — | — | — | — | — |
| webbase-1M | uneven (hub) | SELL_C_Sigma | 3083.3 | 3040.0 | 2.01 | 2.04 | 18.6 | 4.5% | 64.70 | 84.5% | — | — | — |
| webbase-1M | uneven (hub) | Merge_CSR | 233.8 | 209.1 | 26.56 | 29.71 | 244.9 | 55.3% | 52.59 | 66.9% | — | — | — |
| gupta2 | uneven (dense) | CSR_ALG1 | 156.1 | 131.2 | 54.44 | 64.77 | 334.6 | 83.3% | 52.19 | 98.0% | — | — | — |
| gupta2 | uneven (dense) | CSR_ALG2 | 147.6 | 133.3 | 57.58 | 63.76 | 353.9 | 85.2% | 52.34 | 95.2% | — | — | — |
| gupta2 | uneven (dense) | CSR_Scalar | 1149.4 | 1076.7 | 7.39 | 7.89 | 45.4 | 11.2% | 56.94 | 36.4% | — | — | — |
| gupta2 | uneven (dense) | CSR_Vector | 177.9 | 145.8 | 47.75 | 58.29 | 293.5 | 77.3% | 51.92 | 85.3% | — | — | — |
| gupta2 | uneven (dense) | ELL | 5405.6 | 5366.1 | 1.57 | 1.58 | 9.7 | 3.4% | 84.37 | 36.9% | — | — | — |
| gupta2 | uneven (dense) | SELL_C_Sigma | 5354.3 | 5337.5 | 1.59 | 1.59 | 9.8 | 2.1% | 53.62 | 85.1% | — | — | — |
| gupta2 | uneven (dense) | Merge_CSR | 244.4 | 218.8 | 34.76 | 38.84 | 213.6 | 49.4% | 52.09 | 70.4% | — | — | — |

## 2. Fastest Custom Kernel vs. Fastest cuSPARSE (Batch GFLOP/s)

| Matrix | Pattern | Fastest Custom | Custom Batch (us) | Custom Batch GFLOP/s | Fastest cuSPARSE | cuSPARSE Batch (us) | cuSPARSE Batch GFLOP/s | Custom / cuSPARSE |
|---|---|---|---:|---:|---|---:|---:|---:|
| cant | even-long (SPD) | CSR_Vector | 126.3 | 63.44 | CSR_ALG1 | 125.4 | 63.92 | 0.992x |
| consph | even-long (SPD) | CSR_Vector | 185.5 | 64.80 | CSR_ALG1 | 181.2 | 66.33 | 0.977x |
| FEM_3D_thermal2 | even-short (SPD) | SELL_C_Sigma | 112.8 | 61.86 | CSR_ALG1 | 111.1 | 62.83 | 0.984x |
| parabolic_fem | even-short (SPD) | ELL | 115.6 | 63.57 | CSR_ALG1 | 127.7 | 57.54 | 1.105x |
| thermal2 | even-short (SPD) | SELL_C_Sigma | 310.8 | 55.22 | CSR_ALG2 | 288.4 | 59.51 | 0.928x |
| rma10 | moderate | SELL_C_Sigma | 42.1 | 112.77 | CSR_ALG1 | 78.5 | 60.45 | 1.866x |
| scircuit | uneven | CSR_Scalar | 34.1 | 56.25 | CSR_ALG2 | 38.0 | 50.45 | 1.115x |
| web-Google | uneven | CSR_Scalar | 224.2 | 45.54 | CSR_ALG2 | 233.3 | 43.76 | 1.041x |
| webbase-1M | uneven (hub) | Merge_CSR | 209.1 | 29.71 | CSR_ALG2 | 106.7 | 58.23 | 0.510x |
| gupta2 | uneven (dense) | CSR_Vector | 145.8 | 58.29 | CSR_ALG1 | 131.2 | 64.77 | 0.900x |
