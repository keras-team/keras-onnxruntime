
def __getattr__(name):
    def dummy(*args, **kwargs):
        pass
    return dummy
