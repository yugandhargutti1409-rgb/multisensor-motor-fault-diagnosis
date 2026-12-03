# Data audit tables (generated)

Dataset kind: **paderborn**
Manifest fingerprint: `57e2321118913d10`

## Bearings

bearing_id   location     origin                                       method extent      label  n_recordings  conditions
      K001    healthy       none                                          NaN    NaN    healthy            80           4
      K002    healthy       none                                          NaN    NaN    healthy            80           4
      K003    healthy       none                                          NaN    NaN    healthy            80           4
      K004    healthy       none                                          NaN    NaN    healthy            80           4
      K005    healthy       none                                          NaN    NaN    healthy            80           4
      K006    healthy       none                                          NaN    NaN    healthy            80           4
      KA01 outer_ring artificial                                EDM machining      1 outer_ring            80           4
      KA03 outer_ring artificial                            electric engraver      2 outer_ring            80           4
      KA04 outer_ring       real                               lifetime  test      1 outer_ring            80           4
      KA05 outer_ring artificial                            electric engraver      1 outer_ring            80           4
      KA06 outer_ring artificial                            electric engraver      2 outer_ring            80           4
      KA07 outer_ring artificial                                      drilled      1 outer_ring            80           4
      KA08 outer_ring artificial                                      drilled      2 outer_ring            80           4
      KA09 outer_ring artificial                                      drilled      2 outer_ring            80           4
      KA15 outer_ring       real                               lifetime  test      1 outer_ring            80           4
      KA16 outer_ring       real                lifetime  test lifetime  test    2 2 outer_ring            80           4
      KA22 outer_ring       real                               lifetime  test      1 outer_ring            80           4
      KA30 outer_ring       real                               lifetime  test      1 outer_ring            80           4
      KB23   combined       real lifetime  test lifetime  test lifetime  test  1 2 2   excluded            80           4
      KB24   combined       real                lifetime  test lifetime  test  3 n/a   excluded            80           4
      KB27   combined       real                lifetime  test lifetime  test    1 1   excluded            80           4
      KI01 inner_ring artificial                                          n/a      1 inner_ring            80           4
      KI03 inner_ring artificial                            electric engraver      1 inner_ring            80           4
      KI04   combined       real                lifetime  test lifetime  test  1 n/a   excluded            80           4
      KI05 inner_ring artificial                            electric engraver      1 inner_ring            80           4
      KI07 inner_ring artificial                            electric engraver      2 inner_ring            80           4
      KI08 inner_ring artificial                            electric engraver      2 inner_ring            80           4
      KI14   combined       real                lifetime  test lifetime  test  1 n/a   excluded            80           4
      KI16 inner_ring       real                               lifetime  test      3 inner_ring            80           4
      KI17 inner_ring       real                lifetime  test lifetime  test    1 1 inner_ring            80           4
      KI18 inner_ring       real                               lifetime  test      2 inner_ring            80           4
      KI21 inner_ring       real                               lifetime  test      1 inner_ring            80           4

## Summary

```json
{
  "dataset_kind": "paderborn",
  "manifest_fingerprint": "57e2321118913d10",
  "n_bearings": 32,
  "n_recordings": 2560,
  "bearings_by_label": {
    "excluded": 5,
    "healthy": 6,
    "inner_ring": 9,
    "outer_ring": 12
  },
  "bearings_by_location_origin": [
    {
      "location": "combined",
      "origin": "real",
      "n": 5
    },
    {
      "location": "healthy",
      "origin": "none",
      "n": 6
    },
    {
      "location": "inner_ring",
      "origin": "artificial",
      "n": 5
    },
    {
      "location": "inner_ring",
      "origin": "real",
      "n": 4
    },
    {
      "location": "outer_ring",
      "origin": "artificial",
      "n": 7
    },
    {
      "location": "outer_ring",
      "origin": "real",
      "n": 5
    }
  ],
  "recordings_by_label": {
    "excluded": 400,
    "healthy": 480,
    "inner_ring": 720,
    "outer_ring": 960
  },
  "recordings_by_condition": {
    "N09_M07_F10": 640,
    "N15_M01_F10": 640,
    "N15_M07_F04": 640,
    "N15_M07_F10": 640
  },
  "fs_values": [
    64000.0,
    NaN
  ],
  "fs_timestamps": {
    "min": 63998.934772764085,
    "max": 72961.54681087175,
    "median": 64000.10949698113
  },
  "n_samples": {
    "min": 249940,
    "max": 299038,
    "median": 256001.0
  },
  "duration_s": {
    "min": 3.9053125,
    "max": 4.67246875
  },
  "recordings_with_nonfinite": 0,
  "recordings_with_zero_std": 0,
  "missing_recordings": [],
  "unreadable_files": [
    {
      "recording_id": "N15_M01_F10_KA08_2",
      "read_error": "cannot be read as a MATLAB file (Expecting matrix here). Re-extract the archive."
    }
  ],
  "timing_anomalies": [
    {
      "recording_id": "N15_M01_F10_K002_10",
      "n_samples": 291847.0,
      "fs_timestamps": 72961.54681087175,
      "short_step_fraction": 0.1711793206005907
    },
    {
      "recording_id": "N15_M07_F10_K002_18",
      "n_samples": 278265.0,
      "fs_timestamps": 69566.04463237604,
      "short_step_fraction": 0.11016876060144323
    },
    {
      "recording_id": "N15_M07_F10_K006_12",
      "n_samples": 265871.0,
      "fs_timestamps": 66467.53553761446,
      "short_step_fraction": 0.05557979463647647
    },
    {
      "recording_id": "N15_M07_F04_KA01_16",
      "n_samples": 277049.0,
      "fs_timestamps": 69262.02962512425,
      "short_step_fraction": 0.10461003147469031
    },
    {
      "recording_id": "N15_M07_F10_KA01_15",
      "n_samples": 273851.0,
      "fs_timestamps": 68462.53660395106,
      "short_step_fraction": 0.08974986306372101
    },
    {
      "recording_id": "N09_M07_F10_KA03_4",
      "n_samples": 280890.0,
      "fs_timestamps": 70222.41519889337,
      "short_step_fraction": 0.12380691305106288
    },
    {
      "recording_id": "N15_M07_F04_KA03_2",
      "n_samples": 277114.0,
      "fs_timestamps": 69278.30185659113,
      "short_step_fraction": 0.10490666262499414
    },
    {
      "recording_id": "N15_M07_F04_KA03_3",
      "n_samples": 264362.0,
      "fs_timestamps": 66090.3913438803,
      "short_step_fraction": 0.043671343352461214
    },
    {
      "recording_id": "N15_M07_F04_KA03_19",
      "n_samples": 278492.0,
      "fs_timestamps": 69622.75744491785,
      "short_step_fraction": 0.11119928471656175
    },
    {
      "recording_id": "N15_M07_F10_KA03_2",
      "n_samples": 283668.0,
      "fs_timestamps": 70916.81824965218,
      "short_step_fraction": 0.1357260449752703
    },
    {
      "recording_id": "N15_M07_F10_KA03_3",
      "n_samples": 277314.0,
      "fs_timestamps": 69328.30930745485,
      "short_step_fraction": 0.10582626851247508
    },
    {
      "recording_id": "N15_M07_F10_KA03_5",
      "n_samples": 276969.0,
      "fs_timestamps": 69242.0666378876,
      "short_step_fraction": 0.104268363132203
    },
    {
      "recording_id": "N15_M07_F10_KA03_6",
      "n_samples": 280640.0,
      "fs_timestamps": 70159.75,
      "short_step_fraction": 0.12237073250688607
    },
    {
      "recording_id": "N15_M07_F10_KA03_9",
      "n_samples": 271106.0,
      "fs_timestamps": 67776.32972222712,
      "short_step_fraction": 0.07682632190479703
    },
    {
      "recording_id": "N15_M07_F04_KA05_9",
      "n_samples": 274930.0,
      "fs_timestamps": 68732.27939853667,
      "short_step_fraction": 0.09480265814082908
    },
    {
      "recording_id": "N15_M07_F04_KA05_15",
      "n_samples": 268315.0,
      "fs_timestamps": 67078.75104870622,
      "short_step_fraction": 0.06327660874945028
    },
    {
      "recording_id": "N15_M07_F10_KA05_2",
      "n_samples": 284704.0,
      "fs_timestamps": 71175.76522183872,
      "short_step_fraction": 0.14032166854581793
    },
    {
      "recording_id": "N15_M07_F10_KA06_4",
      "n_samples": 270023.0,
      "fs_timestamps": 67505.52165564387,
      "short_step_fraction": 0.07157194598958604
    },
    {
      "recording_id": "N09_M07_F10_KA07_4",
      "n_samples": 272678.0,
      "fs_timestamps": 68169.30831525486,
      "short_step_fraction": 0.0842131899646835
    },
    {
      "recording_id": "N09_M07_F10_KA07_8",
      "n_samples": 277336.0,
      "fs_timestamps": 69333.7796556994,
      "short_step_fraction": 0.10592604611751132
    },
    {
      "recording_id": "N09_M07_F10_KA07_11",
      "n_samples": 268126.0,
      "fs_timestamps": 67031.2715031466,
      "short_step_fraction": 0.06242237762237762
    },
    {
      "recording_id": "N15_M01_F10_KA07_11",
      "n_samples": 278010.0,
      "fs_timestamps": 69502.27229582577,
      "short_step_fraction": 0.10900366534896352
    },
    {
      "recording_id": "N15_M07_F04_KA07_1",
      "n_samples": 267518.0,
      "fs_timestamps": 66879.32151467382,
      "short_step_fraction": 0.05938688008612537
    },
    {
      "recording_id": "N15_M07_F10_KA07_17",
      "n_samples": 276965.0,
      "fs_timestamps": 69241.02961602801,
      "short_step_fraction": 0.10421932092257477
    },
    {
      "recording_id": "N15_M07_F04_KA08_7",
      "n_samples": 276412.0,
      "fs_timestamps": 69102.76477862775,
      "short_step_fraction": 0.10169638690211316
    },
    {
      "recording_id": "N15_M07_F04_KA09_10",
      "n_samples": 278296.0,
      "fs_timestamps": 69573.7723190393,
      "short_step_fraction": 0.11031459422555202
    },
    {
      "recording_id": "N15_M07_F10_KA09_3",
      "n_samples": 277605.0,
      "fs_timestamps": 69401.01484241284,
      "short_step_fraction": 0.10715623694183081
    },
    {
      "recording_id": "N15_M07_F04_KA15_6",
      "n_samples": 278139.0,
      "fs_timestamps": 69534.50743535705,
      "short_step_fraction": 0.1095930796942525
    },
    {
      "recording_id": "N15_M01_F10_KA16_5",
      "n_samples": 267664.0,
      "fs_timestamps": 66915.90026295441,
      "short_step_fraction": 0.060086750877035675
    },
    {
      "recording_id": "N09_M07_F10_KA22_12",
      "n_samples": 263736.0,
      "fs_timestamps": 65933.7852518016,
      "short_step_fraction": 0.041132197091777734
    },
    {
      "recording_id": "N09_M07_F10_KA22_18",
      "n_samples": 277202.0,
      "fs_timestamps": 69300.25,
      "short_step_fraction": 0.10537119274461491
    },
    {
      "recording_id": "N15_M01_F10_KA22_4",
      "n_samples": 277358.0,
      "fs_timestamps": 69339.27965805188,
      "short_step_fraction": 0.10602941335535068
    },
    {
      "recording_id": "N15_M07_F10_KA22_18",
      "n_samples": 277166.0,
      "fs_timestamps": 69291.27222813848,
      "short_step_fraction": 0.1051684014936951
    },
    {
      "recording_id": "N15_M01_F10_KA30_10",
      "n_samples": 274604.0,
      "fs_timestamps": 68650.81606859124,
      "short_step_fraction": 0.09328011711452533
    },
    {
      "recording_id": "N15_M01_F10_KB23_19",
      "n_samples": 282475.0,
      "fs_timestamps": 70618.51510254099,
      "short_step_fraction": 0.13742857749739798
    },
    {
      "recording_id": "N15_M07_F04_KB23_3",
      "n_samples": 278869.0,
      "fs_timestamps": 69717.05963901956,
      "short_step_fraction": 0.11291363655923232
    },
    {
      "recording_id": "N09_M07_F10_KB24_1",
      "n_samples": 263829.0,
      "fs_timestamps": 65957.11989803093,
      "short_step_fraction": 0.040935761177737014
    },
    {
      "recording_id": "N09_M07_F10_KB27_7",
      "n_samples": 263922.0,
      "fs_timestamps": 65980.2570553296,
      "short_step_fraction": 0.04141769696234858
    },
    {
      "recording_id": "N09_M07_F10_KB27_15",
      "n_samples": 272645.0,
      "fs_timestamps": 68161.0,
      "short_step_fraction": 0.08405833247751647
    },
    {
      "recording_id": "N15_M01_F10_KB27_8",
      "n_samples": 280916.0,
      "fs_timestamps": 70228.77252888177,
      "short_step_fraction": 0.12384885107594824
    },
    {
      "recording_id": "N15_M01_F10_KB27_12",
      "n_samples": 290027.0,
      "fs_timestamps": 72506.74810282512,
      "short_step_fraction": 0.16335431995752106
    },
    {
      "recording_id": "N15_M01_F10_KI03_12",
      "n_samples": 272688.0,
      "fs_timestamps": 68171.75,
      "short_step_fraction": 0.08426510981454928
    },
    {
      "recording_id": "N15_M07_F04_KI03_3",
      "n_samples": 283281.0,
      "fs_timestamps": 70820.01514569875,
      "short_step_fraction": 0.1341570177915843
    },
    {
      "recording_id": "N15_M07_F04_KI05_2",
      "n_samples": 274949.0,
      "fs_timestamps": 68737.0441006922,
      "short_step_fraction": 0.09489067023582641
    },
    {
      "recording_id": "N15_M07_F04_KI05_7",
      "n_samples": 276352.0,
      "fs_timestamps": 69087.7647752365,
      "short_step_fraction": 0.10140003111984397
    },
    {
      "recording_id": "N15_M07_F04_KI05_9",
      "n_samples": 269468.0,
      "fs_timestamps": 67366.99492290146,
      "short_step_fraction": 0.06889526361298415
    },
    {
      "recording_id": "N09_M07_F10_KI07_2",
      "n_samples": 279219.0,
      "fs_timestamps": 69804.50746426021,
      "short_step_fraction": 0.11450193039130716
    },
    {
      "recording_id": "N15_M01_F10_KI07_7",
      "n_samples": 275165.0,
      "fs_timestamps": 68791.02206766185,
      "short_step_fraction": 0.09591734383858354
    },
    {
      "recording_id": "N15_M07_F10_KI07_2",
      "n_samples": 274149.0,
      "fs_timestamps": 68537.0586298459,
      "short_step_fraction": 0.0911514948130207
    },
    {
      "recording_id": "N09_M07_F10_KI08_9",
      "n_samples": 276777.0,
      "fs_timestamps": 69194.04439425775,
      "short_step_fraction": 0.10335795011128132
    },
    {
      "recording_id": "N15_M07_F04_KI08_4",
      "n_samples": 278521.0,
      "fs_timestamps": 69630.0446739915,
      "short_step_fraction": 0.11134568433146633
    },
    {
      "recording_id": "N15_M07_F10_KI08_12",
      "n_samples": 276780.0,
      "fs_timestamps": 69194.77959648632,
      "short_step_fraction": 0.10337489477164091
    },
    {
      "recording_id": "N15_M07_F04_KI14_3",
      "n_samples": 272879.0,
      "fs_timestamps": 68219.55106345554,
      "short_step_fraction": 0.08516260013632465
    },
    {
      "recording_id": "N15_M07_F10_KI14_18",
      "n_samples": 265780.0,
      "fs_timestamps": 66444.8636801665,
      "short_step_fraction": 0.05077150564943054
    },
    {
      "recording_id": "N15_M07_F10_KI14_20",
      "n_samples": 274159.0,
      "fs_timestamps": 68539.52931597971,
      "short_step_fraction": 0.09119558794563719
    },
    {
      "recording_id": "N15_M01_F10_KI16_1",
      "n_samples": 278039.0,
      "fs_timestamps": 69509.5074326838,
      "short_step_fraction": 0.10913975787482287
    },
    {
      "recording_id": "N15_M01_F10_KI16_3",
      "n_samples": 278077.0,
      "fs_timestamps": 69519.02230110366,
      "short_step_fraction": 0.10931184280556394
    },
    {
      "recording_id": "N15_M07_F04_KI16_1",
      "n_samples": 289013.0,
      "fs_timestamps": 72253.09271267962,
      "short_step_fraction": 0.15924944292970533
    },
    {
      "recording_id": "N15_M07_F04_KI16_16",
      "n_samples": 287568.0,
      "fs_timestamps": 71891.8191868294,
      "short_step_fraction": 0.1530808472460331
    },
    {
      "recording_id": "N09_M07_F10_KI17_8",
      "n_samples": 275426.0,
      "fs_timestamps": 68856.50770003797,
      "short_step_fraction": 0.09718435145683943
    },
    {
      "recording_id": "N09_M07_F10_KI17_10",
      "n_samples": 271560.0,
      "fs_timestamps": 67889.80081641469,
      "short_step_fraction": 0.07897363003988084
    },
    {
      "recording_id": "N15_M01_F10_KI17_10",
      "n_samples": 278078.0,
      "fs_timestamps": 69519.27230118387,
      "short_step_fraction": 0.10931504583262909
    },
    {
      "recording_id": "N15_M01_F10_KI17_19",
      "n_samples": 272671.0,
      "fs_timestamps": 68167.5583135084,
      "short_step_fraction": 0.08417867752227969
    },
    {
      "recording_id": "N15_M07_F04_KI17_3",
      "n_samples": 276282.0,
      "fs_timestamps": 69070.27954286781,
      "short_step_fraction": 0.10107825004252917
    },
    {
      "recording_id": "N15_M07_F04_KI18_1",
      "n_samples": 277460.0,
      "fs_timestamps": 69364.81675490756,
      "short_step_fraction": 0.1065094302221229
    },
    {
      "recording_id": "N09_M07_F10_KI21_17",
      "n_samples": 272336.0,
      "fs_timestamps": 68083.80824186494,
      "short_step_fraction": 0.0826114895257679
    }
  ],
  "timing_anomalies_by_bearing": {
    "K002": 2,
    "K006": 1,
    "KA01": 2,
    "KA03": 9,
    "KA05": 3,
    "KA06": 1,
    "KA07": 6,
    "KA08": 1,
    "KA09": 2,
    "KA15": 1,
    "KA16": 1,
    "KA22": 4,
    "KA30": 1,
    "KB23": 2,
    "KB24": 1,
    "KB27": 4,
    "KI03": 2,
    "KI05": 3,
    "KI07": 3,
    "KI08": 3,
    "KI14": 3,
    "KI16": 4,
    "KI17": 5,
    "KI18": 1,
    "KI21": 1
  },
  "short_step_fraction": {
    "median": 0.0,
    "max": 0.1711793206005907
  }
}
```