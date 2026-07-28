class Log:
    def __init__(self, batch_size):
        self.batch_size = batch_size
        self.expert_diff = [[] for _ in range(batch_size)]
        self.topk_diff = [[] for _ in range(batch_size)]
        self.topk_kl = [[] for _ in range(batch_size)]
        self.topk_tvp = [[] for _ in range (batch_size)]

verification_log = Log(1)
