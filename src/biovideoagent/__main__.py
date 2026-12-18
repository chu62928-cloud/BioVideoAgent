"""Run the same workflow as the installed biovideo command."""
import sys


if __name__ == "__main__":
    if sys.argv[1:2] == ["contract"]:
        from .science.contract_cli import main
        raise SystemExit(main(sys.argv[2:]))
    from .cli import main
    raise SystemExit(main())
