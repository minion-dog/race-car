"""The long calculation, on a processor core of its own: the car drives on meanwhile and no picture has to wait. (In small bits between the pictures, 1 s of calculating took 9 s.)

    c = Core(pipe)             in the driving process. Without a pipe (tests, simulator) the same work is done at once in the same process
    c.ask(n, what, *facts)     begin with what(*facts); facts are copied, so the driving may go on changing its own
    c.answer()                 once for every picture: None = not yet. The answer is given after n pictures even if it was ready sooner: so every drive goes the same way, in the simulator too
    serve(pipe)                the other process: waits for work until the driving process is gone"""
import pickle
import time

WAIT_S = 4.0                                                                        # the other process does not answer for so long after it should have: it is done here


class Core:
    def __init__(self, pipe=None):
        self.pipe, self.job, self.left, self.out, self.t = pipe, 0, 0, None, 0.0
        self.work, self.error = None, None                                          # what is being worked on (to do it here if the other process fails); the last mistake, for the log

    def ask(self, n, what, *facts):
        self.job, self.left, self.out, self.t = self.job + 1, n, None, time.perf_counter()
        self.work = pickle.dumps((what, facts), pickle.HIGHEST_PROTOCOL)
        if self.pipe is not None:
            try:
                self.pipe.send_bytes(self.job.to_bytes(4, "big") + self.work)
                return
            except (OSError, ValueError):
                self.pipe = None
        self.out = done(self.work)

    def answer(self):
        self.left -= 1
        if self.out is None and self.pipe is not None:
            try:
                while self.out is None and self.pipe.poll():
                    job, out = self.pipe.recv()
                    self.out = out if job == self.job else None                     # an answer to an older question is thrown away
            except (EOFError, OSError):
                self.pipe = None
            if self.out is None and self.left <= 0 and time.perf_counter() - self.t > WAIT_S:
                self.pipe = None
        if self.out is None and self.pipe is None:
            self.out = done(self.work)
        if self.out is None or self.left > 0:
            return None
        self.work, (fine, answer) = None, self.out
        self.error = None if fine else answer
        return (answer if fine else None,)


def done(work):
    """(True, answer) or (False, what went wrong)"""
    try:
        what, facts = pickle.loads(work)
        return True, what(*facts)
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, e)


def serve(pipe):
    while True:
        try:
            q = pipe.recv_bytes()
            pipe.send((int.from_bytes(q[:4], "big"), done(q[4:])))
        except (EOFError, OSError):
            return