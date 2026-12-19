from collections.abc import Mapping


def check_required_arguments(
    command: str,
    arguments: Mapping[str, object],
    usage: str,
) -> bool:
    missing = [
        name
        for name, value in arguments.items()
        if value is None or (isinstance(value, str) and not value.strip())
    ]
    if not missing:
        return True

    names = ", ".join(missing)
    print(
        f"Missing required argument(s) for '{command}': {names}.\n"
        f"Usage: {usage}"
    )
    return False
