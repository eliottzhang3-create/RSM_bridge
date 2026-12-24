"""Recorded499 lineage required; external491 step3000 file is an extra audit."""
from pathlib import Path
import stat
from samsone356m_resume_bodylast_eval import provenance as inherited, registry


def verify_t1(args, saved, published_identity):
    if args.model != 't1_resume3000_original':
        raise ValueError('optional source file audit applies only to the exact T1 checkpoint')
    # Same recorded schema/path/cursor/code/geometry/history/source stamp checks
    # as the original loader. This never accepts an absent/altered lineage.
    fields = inherited.recorded(saved['contract'], args.model)
    if (saved['contract']['initialization'] != published_identity
            or published_identity['sha256'] != registry.PUBLISHED_SHA256):
        raise ValueError('T1 published ancestor identity differs')
    path = Path(args.provenance_checkpoint)
    try:
        entry = path.stat()
    except FileNotFoundError:
        return dict(status='RECORDED_LINEAGE_VERIFIED_SOURCE_FILE_UNAVAILABLE',
            recorded_metadata_verified=True, source_file_verified=False,
            source_file_status='MISSING', source_path=str(path), source_schema=491, source_step=3000,
            source_identity_recorded=fields['provenance_identity_recorded'],
            source_contract_sha256_recorded=fields['continuation_recorded']['source_contract_sha256'],
            source_contract_verified=False, source_model_restored=False,
            source_training_state_restored=False, published_identity=published_identity)
    if not stat.S_ISREG(entry.st_mode):
        raise ValueError('T1 provenance path exists but is not a regular file: '+str(path))
    # Existing but wrong, unreadable or corrupt files still fail; do not turn
    # a failed external verification into a recorded-only success.
    result = inherited.verify(args, saved, published_identity)
    return dict(result, recorded_metadata_verified=True, source_file_verified=True,
                source_file_status='VERIFIED', source_path=str(path))
