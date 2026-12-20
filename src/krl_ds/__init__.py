# -*- coding: utf-8 -*-
"""Paket krl_ds: pipeline Data Science prediksi volume dan simulasi kepadatan KRL Jabodetabek.

Tahapan (mengikuti alur pada README):
  1. dataio.muat_mentah        - pengumpulan data
  2. dataio.praolah            - pra-pemrosesan
  3. forecasting               - pemodelan (delapan model peramal)
  4. evaluation.uji_bergulir   - evaluasi performa model
  5. simulation / scenarios    - simulasi strategi mitigasi kepadatan
"""

__versi__ = "1.0.0"
