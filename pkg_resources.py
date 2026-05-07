from importlib import resources


def resource_exists(package: str, resource_name: str) -> bool:
    try:
        resources.files(package).joinpath(resource_name).open("rb").close()
        return True
    except FileNotFoundError:
        return False


def resource_filename(package: str, resource_name: str) -> str:
    return str(resources.files(package).joinpath(resource_name))
