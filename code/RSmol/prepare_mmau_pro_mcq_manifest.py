"""CPU-only MMAU-Pro MCQ metadata filtering; no model loading or audio decoding."""
from mmau_pro_mcq_prepare.manifest import main

if __name__ == '__main__':
    raise SystemExit(main())
