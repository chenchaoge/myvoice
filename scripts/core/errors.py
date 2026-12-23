"""可预期的错误类型：打印中文原因并以非零退出码结束。"""


class QvError(Exception):
    """用户能看懂、能照着处理的错误。code是进程退出码。"""

    def __init__(self, message, code=1):
        super().__init__(message)
        self.code = code
