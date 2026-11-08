import yaml
import inspect

def load_yml(path=None):
    if path is None:
        path = inspect.stack()[1][1]
        path = path.rsplit('.', 1)[0] + '.yml'
    with open(path, 'r') as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    return cfg