# MT Revision Dataset Audit

Status: partial
Pairs: 91/160
Independent groups: 91/160

## Coverage
- completed_splits: {'train': 78, 'val': 5, 'test_id': 6, 'test_ood': 2}
- completed_backgrounds: {'uniform': 19, 'layered': 18, 'tilted': 17, 'wavy': 19, 'lateral': 18}
- completed_mechanisms: {'amplitude': 15, 'migration': 15, 'deformation': 13, 'mixed': 14, 'opposite': 15, 'zero': 19}
- completed_observations: {'clean': 9, 'noise': 15, 'static_shift': 14, 'missing_frequency': 13, 'missing_station': 13, 'station_shift': 13, 'combined': 14}
- flags: {'clean_change_below_unit_error_scale': 67, 'inversion_target_not_reached': 6}

## Numerical Integrity
Errors: 0

Target-not-reached and low-response samples are retained and flagged, not called accurate.
