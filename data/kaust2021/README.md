# First KAUST Competition on Spatial Statistics for Large Datasets (2021), Sub-competitions 1b and 2a

Source: KAUST Research Repository, doi:10.25781/KAUST-8VP2V (https://repository.kaust.edu.sa/handle/10754/669153),
"Data for 'Competition on Spatial Statistics for Large Datasets'"; Huang et al. (2021), JABES 26:580-595.
Release archive: `2021-kaust-competition-spatial-statistics-large-datasets.zip` (47,917,334 bytes,
sha256 e346d62941b645c09e794a66e5e7f282e4275015cfbf74a7723ffc2aa3aab249), downloaded in a browser
(the repository blocks scripted access). Licence: not stated in the DOI metadata or in the archive; the files are
redistributed with credit to the organisers (Huang et al. 2021).

Sub-competition 2a: two non-Gaussian Tukey g-and-h fields on the unit square (100,000 locations each), randomly split into
90,000 training and 10,000 test locations. Generating parameters (CompetitionDescriptionAndTrueModels.pdf, Table 2;
Gaussian field Matern sigma2 = 1, beta = 0.1, nu = 1, tau2 = 0):
- NG1 = release dataset01: xi = 1, omega = 2, g = 0.2, h = 0.2 (medium departure from Gaussian)
- NG2 = release dataset02: xi = 1, omega = 2, g = 0.5, h = 0.3 (strong departure)
Metric: RMSE on the 10,000 test locations; the final 2a rank sums each team's ranks on the two datasets.

Files (built from the release without changing any value):
- `2a_NG{1,2}_train.csv` = `Sub-competition_2a/dataset0{1,2}_training.csv` (columns x, y, values).
- `2a_NG{1,2}_test.csv` = `Sub-competition_2a/dataset0{1,2}_testing.csv` (x, y) with the true values
  `Sub-competition_2a/true_measurements/Z_0{1,2}.csv` (one value per line, no header, same order) appended as column `values`.
  Order check: the mean of the 5 nearest training values correlates 0.999 (NG1) and 0.998 (NG2) with the appended truths
  (about 0 after shuffling).
- `description.txt`: as released. `CompetitionDescriptionAndTrueModels.pdf` (cited above) is in the release archive and is
  not redistributed here.
- `release_listing.txt`: every file of the release with size (bytes) and sha256.

sha256:
```
411ffa41dce5d6c95677233097ff53aa9c69614667098b374d027ac16b1710de  2a_NG1_test.csv
132673c1e12df632ad5097e79c881028eafe2b5978f6f536a32ff7e768f5fcee  2a_NG1_train.csv
34f3ce1632ae39228c4a5171f2ac29a72ccfd24dab7161b8cd3be92991462186  2a_NG2_test.csv
70b128fa08b4493b003119f259e9cefb183fdf911b6651b7bc66b9c76a0ffa22  2a_NG2_train.csv
```

# Sub-competition 1b: all sixteen Gaussian fields (G1-G16)

Zero-mean Gaussian fields with a Matern covariance on the unit square, 100,000 locations each, split into 90,000 training
(Sub-competition 1a files) and 10,000 test locations (Sub-competition 1b). Release `datasetNN` is the competition's dataset NN
(PDF Table 1): the organisers' exact-MLE estimates in `Sub-competition_1a/exact_mle_exageostat.txt` match Table 1 at the same
index, and the RMSEs of the organisers' true-parameter predictions recomputed against `Z_NN.csv` reproduce their `RMSE.txt`
(all sixteen fields, relative difference below 3e-7).

G3, G8, G11 and G16 were entered first; the other twelve were added later, built from the same release with the same
procedure, which reproduces the four earlier files byte for byte. Design (PDF Table 1): sigma2 = 1.5; smoothness nu in {0.6, 1.5,
2.3}; effective range (distance where the correlation drops to 5%) in {0.1, 0.3, 0.8} (8 combinations; 0.8 only with nu 0.6
and 1.5); nugget tau2 = 0 (G1-G8) or 0.27 (G9-G16).

| Key | Release | sigma2 | beta | nu | tau2 (nugget) | effective range | organisers' RMSE, true model (estimated parameters) |
|---|---|---|---|---|---|---|---|
| G1 | dataset01 | 1.5 | 0.017526 | 2.3 | 0 | 0.1 | 0.003959355 (0.003959603) |
| G2 | dataset02 | 1.5 | 0.021080 | 1.5 | 0 | 0.1 | 0.02428112 (0.02428144) |
| G3 | dataset03 | 1.5 | 0.030933 | 0.6 | 0 | 0.1 | 0.2273238 (0.2273233) |
| G4 | dataset04 | 1.5 | 0.052579 | 2.3 | 0 | 0.3 | 0.0003185318 (0.0003185171) |
| G5 | dataset05 | 1.5 | 0.063240 | 1.5 | 0 | 0.3 | 0.004655799 (0.0046558) |
| G6 | dataset06 | 1.5 | 0.092798 | 0.6 | 0 | 0.3 | 0.1183191 (0.1183245) |
| G7 | dataset07 | 1.5 | 0.168639 | 1.5 | 0 | 0.8 | 0.001075397 (0.001075434) |
| G8 | dataset08 | 1.5 | 0.247462 | 0.6 | 0 | 0.8 | 0.06578716 (0.06578764) |
| G9 | dataset09 | 1.5 | 0.017526 | 2.3 | 0.27 | 0.1 | 0.5269039 (0.5269085) |
| G10 | dataset10 | 1.5 | 0.021080 | 1.5 | 0.27 | 0.1 | 0.5479437 (0.5479393) |
| G11 | dataset11 | 1.5 | 0.030933 | 0.6 | 0.27 | 0.1 | 0.6160906 (0.6160862) |
| G12 | dataset12 | 1.5 | 0.052579 | 2.3 | 0.27 | 0.3 | 0.5242739 (0.52424) |
| G13 | dataset13 | 1.5 | 0.063240 | 1.5 | 0.27 | 0.3 | 0.5257707 (0.525782) |
| G14 | dataset14 | 1.5 | 0.092798 | 0.6 | 0.27 | 0.3 | 0.559105 (0.5591306) |
| G15 | dataset15 | 1.5 | 0.168639 | 1.5 | 0.27 | 0.8 | 0.5239287 (0.5239252) |
| G16 | dataset16 | 1.5 | 0.247462 | 0.6 | 0.27 | 0.8 | 0.537745 (0.5377247) |

Files: `1b_GNN_train.csv` = `Sub-competition_1a/datasetNN_training.csv` (x, y, values);
`1b_GNN_test.csv` = `Sub-competition_1b/datasetNN_testing.csv` (x, y) + `Sub-competition_1b/true_measurements/Z_NN.csv`
appended as `values` (same order). Every file: 90,000 / 10,000 rows, no missing values, no duplicated locations.
Order check (5-nearest-neighbour mean vs truth; about 0 after shuffling): G1 0.998, G2 0.997, G3 0.972, G4 1.000, G5 1.000, G6 0.992, G7 1.000, G8 0.997, G9 0.904, G10 0.899, G11 0.873, G12 0.924, G13 0.924, G14 0.907, G15 0.939, G16 0.928.

sha256:
```
ebad46b2fe5a9c48f9e380d60a7e2022af24f89eac4f8ec8b85417afd83420ed  1b_G01_train.csv
db362b0d9dbe4a2039840286017949b18d9bfb87d195826af368f9ea3c18b9cb  1b_G01_test.csv
c4b6ce9cb1cbdd2047a45c9b5f78d99d12efe88374c35ee8c79b3bc20c314617  1b_G02_train.csv
5cd87f9e88902664947b427212b82b48b645b2a208586cb16814f9b17bcff470  1b_G02_test.csv
85e4a95a891627a5f8e0449164b7d8407eed502cf534b0d7f1af2626d2ac3b05  1b_G03_train.csv
ad82504a8af8a93b6582bcf6bf3833fd6886fb1d45f345a29e3b4cda7842a58c  1b_G03_test.csv
ccba8239425de23e076642fd20c41e2015bbdc3366d4f0cb678d999cf9fb66b5  1b_G04_train.csv
fc98300d36b6489bebd0ad446541fe67ed00c37364d47701c0a1982211733674  1b_G04_test.csv
0f079ed696cd27ba4b0f41684bbe68120167914d7e22a2cf55f2790642f3f5c8  1b_G05_train.csv
d5251c2a1c17c8ae5d50a8eabb750507e37162309abb162b97ff6f89a2f74cd9  1b_G05_test.csv
9724ef0f32df017c6fb35d73288866492204e4713b68db782c28b2cb0bc242c8  1b_G06_train.csv
d5e3c5a85b2a15eb24cf617819068d331571951c672ee27f80d85f5a1ebabe44  1b_G06_test.csv
3607b8acd4a7fcb4dc394ad2b249d742bb0e6579a8b92fc0d0a89426ad8fc07c  1b_G07_train.csv
cff991a2a22987e42df29b1227c7b157aefe0d5bbe6659f1d5d9568b216e80c8  1b_G07_test.csv
edfd0c72ef983828ae3754c3070a530976e2068a9ee3eee4d15b60dc302b3226  1b_G08_train.csv
02afe2feb14dd9a4dfbae54c8b6b9c6b6c3aff736d829d95d6e36b9ea1457b1c  1b_G08_test.csv
72d4c77faca498d904ee526fae80406f6ab3067ad7b7fcbb207ccece12905698  1b_G09_train.csv
1a3f3e4d920fcfebd8b7fb582ba874f513e2ad4fba3ebde075d69a2f5066c350  1b_G09_test.csv
56f8d93c5b4e34dcd85a7cca0073251a13559cba7554d54c2316f4ec2fe8d82a  1b_G10_train.csv
6a4af6138e71c795203eed5b0b37e4b1fad291d8a191ea9e7945f3b47a2ad542  1b_G10_test.csv
8794b3560e1e275fcdcfae34bf05df36b88d02755e710fb71f405590d1133e7e  1b_G11_train.csv
93b39625c7a77ee5b6e4bec3430456c81ab0627fc089c1b17e6fbdccb076fe93  1b_G11_test.csv
d13681ca549473a3a9e0a99cc04d580f33b0ddbff54832330ee17669ef7b56f1  1b_G12_train.csv
b1f798393ad010c94ee44af23842097c0bf8bebac0227fd441161a18b55318fb  1b_G12_test.csv
747430e04e3a4b46fae89dd22db270ca2939a81111bceb8b6b41d04bcd527855  1b_G13_train.csv
16986521b59afce46dfa42100179e9d0baf4c29fbcf71e1316fc0548b655ad39  1b_G13_test.csv
5b6ddc13999fb31765f2f764d9cad82decf5fd4e9e9baac3dc8d04d75b9d5f19  1b_G14_train.csv
42a9482e7be69f1fab5171f8752b17b4ecf027cae86cb259ad08c2a22f60dd84  1b_G14_test.csv
ec97a30894c8076ae6e9641fb5466607eac38e1af65f71d3dfd93fd707e6e4d2  1b_G15_train.csv
fd24d1b61670e205f70fa8573d47baee70695153c3ac32a68a2c1de57600e5ab  1b_G15_test.csv
203a6d9d5a5b29fd4248e9f500e522fa89d57a54c9909de2be4c3269f7dd1d5b  1b_G16_train.csv
78f9786f7934a7784b16e879486642cb1a0baa6db3ee298788ec4db2ffc7c4d4  1b_G16_test.csv
```

## Published per-submission RMSE (organisers' assessment sheet)

The organisers' Google Sheet "full assessment for each team", linked from the competition
page (https://stsds.kaust.edu.sa/2021-kaust-competition-spatial-statistics-large-datasets, link http://bit.ly/2MWrTeL ->
https://docs.google.com/spreadsheets/d/1m-u9EnUHTqKrpmoJup4In2ykDbb9afPPW-p-v7nWQgo), exported as xlsx on 2026-11-13
(sha256 of that export f7cda5a738cf44881d784bf1da57660afa82af471f7facb8b9d2e730dd5ee294). It is not redistributed here,
because its Participants sheet lists names and affiliations; the scores are public at the link above.

`leaderboard_{1b,2a,2b}.csv` are extracted from its sheets 1b, 2a and 2b: one row per submission, one column per dataset, the RMSE as given
(the per-dataset rank in the sheet is dropped). 1b: 31 submissions x 16 datasets; 2a and 2b: 23 submissions x 2 datasets.
Check: on 1b datasets 3, 8, 11 and 16 (and on all sixteen) the best submission is at the organisers' true-model RMSE (0.22731 vs 0.22732 on
dataset 3), consistent with the dataset numbering of the release.
