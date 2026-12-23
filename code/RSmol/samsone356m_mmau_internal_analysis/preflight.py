"""Independent samsone356m_mmau_internal_analysis entry point."""
from . import config
from samsone356m_internal_common import preflight as shared

def main(argv=None):
    return shared.main(config, argv)

if __name__ == "__main__":
    raise SystemExit(main())
