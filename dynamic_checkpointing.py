import taichi as ti

ITERATIONS = 1000
LEARNING_ITERATIONS = 1000
CHECKPOINTS = 20
LEARNING_RATE = 1e-2
SEED = 1
INT_MAX = 2147483647

ti.init(arch=ti.cpu, random_seed=SEED)
scalar = lambda: ti.field(dtype=ti.f64)
scalar_int = lambda: ti.field(dtype=ti.i32)

dt = 1e-3
target = 3
a_initial = 5

@ti.dataclass
class Checkpoint:
    level: ti.i32
    time_step: ti.i32
    x: ti.f64
    x_grad: ti.f64
    v: ti.f64
    v_grad: ti.f64
    
    @ti.func
    def reset(self):
        self.level = 0
        self.time_step = 0
        self.x = 0
        self.x_grad = 0
        self.v = 0
        self.v_grad = 0
        
def debug_print_cp():
    for i in range(CHECKPOINTS + 1):
        print(f'checkpoint {i}\nlevel:{checkpoints[i].level}\ntimestep:{checkpoints[i].time_step}\nx:{checkpoints[i].x}\nx grad:{checkpoints[i].x_grad}\nv:{checkpoints[i].v}\nv grad:{checkpoints[i].v_grad}\n\n')
    
def allocate_fwd(a_val: ti.f64):
    global num_checkpoints
    global next_level
    global current_level
    global x_fwd
    global v_fwd
    global a
    global loss
    global checkpoints
    
    checkpoints = Checkpoint.field()
    num_checkpoints = scalar_int()
    next_level = scalar_int()
    current_level = scalar_int()
    x_fwd = scalar()
    v_fwd = scalar()
    a = scalar()
    loss = scalar()
    
    ti.root.dense(ti.i, 2).place(x_fwd)
    ti.root.dense(ti.i, 2).place(v_fwd)
    
    ti.root.place(a)
    ti.root.place(a.grad)
    ti.root.place(loss)
    ti.root.place(loss.grad)
    
    ti.root.place(num_checkpoints)
    ti.root.place(next_level)
    ti.root.place(current_level)
    
    ti.root.dense(ti.i, CHECKPOINTS + 1).place(checkpoints)
    
    loss[None] = 0
    a[None] = a_val
    x_fwd[0] = 0
    v_fwd[0] = 0
    
def allocate_bkwd(biggest_diff: int):
    global x_bkwd
    global v_bkwd
    x_bkwd = scalar()
    v_bkwd = scalar()
    ti.root.dense(ti.i, biggest_diff).place(x_bkwd)
    ti.root.dense(ti.i, biggest_diff).place(x_bkwd.grad)
    ti.root.dense(ti.i, biggest_diff).place(v_bkwd)
    ti.root.dense(ti.i, biggest_diff).place(v_bkwd.grad)
    
@ti.kernel
def reset():
    loss[None] = 0
    loss.grad[None] = 0
    a.grad[None] = 0
    
    x_fwd[0] = 0
    v_fwd[0] = 0
    x_fwd[1] = 0 #initial condition
    x_fwd[1] = 0 #initial condition
    
    for i in range(CHECKPOINTS + 1):
        checkpoints[i].reset()
        
    checkpoints[0].level = INT_MAX
    num_checkpoints[None] = 1
    next_level[None] = 0
    current_level[None] = INT_MAX
    
@ti.kernel 
def reset_sim(biggest_diff: int):
    for i in range(biggest_diff):
        x_bkwd[i] = 0
        v_bkwd[i] = 0    
       
@ti.kernel
def reset_grads(biggest_diff: int):
    for i in range(biggest_diff):
        x_bkwd.grad[i] = 0
        v_bkwd.grad[i] = 0    
       
@ti.kernel
def load_state(iter: int):
    x_bkwd[0] = checkpoints[iter].x
    v_bkwd[0] = checkpoints[iter].v
    
@ti.kernel
def load_grad(iter: int, sim_len: int):
    x_bkwd.grad[sim_len] = checkpoints[iter].x_grad
    v_bkwd.grad[sim_len] = checkpoints[iter].v_grad
    
@ti.kernel
def save_grad(iter: int):
    checkpoints[iter].x_grad = x_bkwd.grad[0]
    checkpoints[iter].v_grad = v_bkwd.grad[0]
       
@ti.func
def swap(i, j):
    tmp = checkpoints[i]
    checkpoints[i] = checkpoints[j]
    checkpoints[j] = tmp
  
@ti.kernel
def partition(low: ti.i32, high: ti.i32) -> ti.i32:
    pivot = checkpoints[high].time_step
    i = low - 1
    for j in range(low, high):
        if checkpoints[j].time_step < pivot:
            i += 1
            swap(i, j)
    swap(i + 1, high)
    return i + 1

def quicksort(low: ti.i32, high: ti.i32):
    if low < high:
        p = partition(low, high)
        quicksort(low, p - 1)
        quicksort(p + 1, high)
    
def sort():
    quicksort(0, int(num_checkpoints[None]))
    
@ti.kernel
def load_state_fwd():
    x_fwd[0] = x_fwd[1]
    v_fwd[0] = v_fwd[1]
    x_fwd[1] = 0
    v_fwd[1] = 0
    
@ti.kernel
def step_fwd():
    v_fwd[1] += v_fwd[0] + a[None] * dt
    x_fwd[1] += x_fwd[0] + v_fwd[1] * dt
    
@ti.kernel
def random_thing_fwd():
    x_fwd[1] += 0.5 * a[None] * dt * dt
    
@ti.kernel
def checkpoint_allocation(iter: int):
    checkpoints[num_checkpoints[None]].level = next_level[None]
    checkpoints[num_checkpoints[None]].time_step = iter
    checkpoints[num_checkpoints[None]].x = x_fwd[1]
    checkpoints[num_checkpoints[None]].v = v_fwd[1]
    current_level[None] = next_level[None]
    num_checkpoints[None] = num_checkpoints[None] + 1
    
    if num_checkpoints[None] <= CHECKPOINTS:
        next_level[None] = 0
    else:
        time_step = -1
        d_ind = -1
        for i in range(0, num_checkpoints[None]):
            for j in range(0, num_checkpoints[None]):
                if (checkpoints[i].level > checkpoints[j].level and checkpoints[i].time_step > checkpoints[j].time_step
                    and checkpoints[j].time_step > time_step):
                    time_step = checkpoints[j].time_step
                    d_ind = j
        if d_ind != -1:
            checkpoints[d_ind] = checkpoints[num_checkpoints[None] - 1]
            num_checkpoints[None] -= 1
            next_level[None] = 0
        else:
            num_checkpoints[None] -= 1
            next_level[None] = current_level[None] + 1
            
def substep(iter: int):
    load_state_fwd()
    
    step_fwd()
    random_thing_fwd()
        
    checkpoint_allocation(iter)
            
def forward():
    for i in range(1, ITERATIONS + 1):
        substep(i)
    sort()
    biggest_diff = 0
    for i in range(1, int(num_checkpoints[None] + 1)):
        biggest_diff = max(biggest_diff, checkpoints[i].time_step - checkpoints[i - 1].time_step)
    return biggest_diff + 1

def load_fwd_bkwd():
    x_bkwd[0] = x_fwd[1]
    v_bkwd[0] = v_fwd[1]
    
@ti.kernel
def calc_loss():
    diff = target - x_bkwd[0]
    loss[None] += diff * diff
    
@ti.kernel
def loss_grads(num_checkpoints: int):
    checkpoints[num_checkpoints - 1].x_grad = x_bkwd.grad[0]
    checkpoints[num_checkpoints - 1].v_grad = v_bkwd.grad[0]
    # x_bkwd.grad[checkpoints[num_checkpoints].time_step - checkpoints[num_checkpoints - 1].time_step + 1] = x_bkwd.grad[0]
    # v_bkwd.grad[checkpoints[num_checkpoints].time_step - checkpoints[num_checkpoints - 1].time_step + 1] = v_bkwd.grad[0]
    
@ti.kernel
def step_bkwd(iter: int):
    v_bkwd[iter] += v_bkwd[iter - 1] + a[None] * dt
    x_bkwd[iter] += x_bkwd[iter - 1] + v_bkwd[iter] * dt
    
@ti.kernel
def random_thing_bkwd(iter: int):
    x_bkwd[iter] += 0.5 * a[None] * dt * dt

def backward(iter: int, biggest_diff: int, num_checkpoints: int):
    reset_sim(biggest_diff)
    load_state(iter)
    
    sim_len = checkpoints[iter + 1].time_step - checkpoints[iter].time_step
    # print(f'iter:{iter} cp1:{checkpoints[iter + 1].time_step}, cp2:{checkpoints[iter].time_step}')
    
    for times in range(1, sim_len + 1):
        step_bkwd(times)
        random_thing_bkwd(times)
    
    # print(f'{checkpoints[iter + 1].x}, {checkpoints[iter + 1].v}\n{x_bkwd[sim_len]}, {v_bkwd[sim_len]}')
    
    # if iter != num_checkpoints - 1:
    load_grad(iter + 1, sim_len)
        
    for times in range(sim_len, 0, -1):
        random_thing_bkwd.grad(times)
        step_bkwd.grad(times)
        # print(f'{checkpoints[iter].time_step+times}, {x_bkwd.grad[times]}, {v_bkwd.grad[times]}')
    
    # print(f'aaaa{checkpoints[iter].time_step}, {x_bkwd.grad[0]}, {v_bkwd.grad[0]}')
        
    save_grad(iter)
    reset_grads(biggest_diff)

if __name__ == '__main__':
    
    for l in range(LEARNING_ITERATIONS):
        ti.reset()
        ti.init()
        allocate_fwd(a_initial)
        reset()
        biggest_diff = forward()
        # debug_print_cp()
        allocate_bkwd(biggest_diff)
        load_fwd_bkwd()
        
        with ti.ad.Tape(loss=loss):
            calc_loss()
        loss_grads(int(num_checkpoints[None]))
        for i in range(int(num_checkpoints[None]) - 2, -1, -1):
            backward(i, biggest_diff, int(num_checkpoints[None]))
            
        if l % 10 == 0:
            print(f'ITERATION:{l}')
            print(f'da/dloss={a.grad[None]} at a={a[None]}')
            print(f'loss={loss[None]}')
        a[None] -= a.grad[None] * LEARNING_RATE
        a_initial = a[None]
