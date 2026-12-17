# MT Revision Dataset Audit

Status: complete
Pairs: 40/40
Independent groups: 40/40

## Coverage
- completed_splits: {'train': 25, 'val': 5, 'test_id': 5, 'test_ood': 5}
- completed_backgrounds: {'uniform': 7, 'layered': 7, 'tilted': 7, 'wavy': 7, 'lateral': 7, 'faulted': 5}
- completed_mechanisms: {'migration': 7, 'opposite': 4, 'zero': 8, 'mixed': 7, 'amplitude': 7, 'deformation': 7}
- completed_observations: {'noise': 7, 'station_shift': 3, 'combined': 8, 'missing_frequency': 6, 'static_shift': 6, 'missing_station': 5, 'clean': 5}
- flags: {'clean_change_below_unit_error_scale': 32, 'inversion_target_not_reached': 1}

## Numerical Integrity
Errors: 0

Target-not-reached and low-response samples are retained and flagged, not called accurate.
