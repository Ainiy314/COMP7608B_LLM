"""Offline contract audit: python -m scripts.check_data_contract --help."""
import argparse
import json

from tools.data_contract import load_contract_data, validate_contract, write_audit


def main():
    parser = argparse.ArgumentParser(description="Validate source CSV against host-reviewed metadata, without model calls")
    parser.add_argument("data")
    parser.add_argument("contract")
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--audit-directory", required=True)
    args = parser.parse_args()
    frame, contract, digest = load_contract_data(args.data, args.contract, source_root=args.source_root)
    report = validate_contract(frame, contract, data_sha256=digest)
    print(json.dumps(write_audit(report, args.audit_directory), ensure_ascii=False))


if __name__ == "__main__":
    main()
