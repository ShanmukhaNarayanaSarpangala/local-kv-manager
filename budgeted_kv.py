import mlx.core as mx
class BudgetedKVCache:
    def __init__(self,max_budget,sink_size=4):
        self.sink_size=sink_size
        self.max_budget=max_budget
        self.keys=None
        self.values=None
        self.offset=0

    def update_and_fetch(self,keys,values):
        if self.keys is None:
            self.keys=keys
            self.values=values
        else:
            self.keys=mx.concatenate([self.keys,keys],axis=2)
            self.values=mx.concatenate([self.values,values],axis=2)
        self.offset+=keys.shape[2]
        cur_len=self.keys.shape[2]
        if cur_len>self.max_budget:
            k_sink=self.keys[:,:,:self.sink_size,:]
            window_len=self.max_budget-self.sink_size
            k_win=self.keys[:,:,-window_len:,:]
            self.keys=mx.concatenate([k_sink,k_win],axis=2)

            v_sink=self.values[:,:,:self.sink_size,:]
            v_win=self.values[:,:,-window_len:,:]
            self.values=mx.concatenate([v_sink,v_win],axis=2)
                        

        return (self.keys,self.values)
    @property
    def state(self):
        return(self.keys,self.values)
    @state.setter
    def state(self,v):
        self.keys,self.values=v
            

def make_budgeted_cache(model,max_budget=1024,sink_size=4):
    num_layers=len(model.layers)
    caches=[]
    for _ in range(0,num_layers):
        bkvcache=BudgetedKVCache(max_budget=max_budget, sink_size=sink_size)
        caches.append(bkvcache)
    return caches
    



