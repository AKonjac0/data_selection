

# def compute_jvp_sketch(data_dicts, model=MODEL, k=256, device="cuda"):
#     """
#     对 LLM 数据生成低秩 JVP sketch embeddings
#     Args:
#         data_dicts: list of dict, 每个 dict 至少包含 "input_ids" 和 "attention_mask"
#         model: torch.nn.Module
#         k: sketch 维度
#         device: "cuda" 或 "cpu"
#     Returns:
#         U_tilde: [n_samples, k] 的低秩 embedding
#         S: [d, k] 随机投影矩阵
#     """
#     model.eval()
#     model = model.to(device)

#     # 展平参数
#     params = tuple(model.parameters())
#     d = sum(p.numel() for p in params)

#     # 随机投影矩阵 S
#     S = torch.randn(d, k, device=device) / k**0.5

#     # 平坦向量拆回参数 tuple
#     def vec_to_params(vec, params_template):
#         out = []
#         offset = 0
#         for p in params_template:
#             numel = p.numel()
#             out.append(vec[offset:offset+numel].view_as(p))
#             offset += numel
#         return tuple(out)

#     # k 个方向对应的参数 tuple 列表
#     S_params_list = [vec_to_params(S[:, j], params) for j in range(k)]

#     # 单样本 JVP
#     def single_jvp(x_dict):
#         x_dict = {k: v.to(device) for k, v in x_dict.items()}

#         def f(params_tuple):
#             # 使用 functional_call 安全调用，不改原模型
#             return functional_call(model, dict(model.named_parameters()), x_dict).logits.flatten()

#         # vmap 批量计算 k 个方向
#         jvp_out = vmap(lambda v: jvp(f, (params,), (v,))[0])(S_params_list)  # shape (k, C)
#         # 聚合成 embedding，这里用 L2 norm，也可直接存向量
#         return jvp_out.norm(dim=1)  # shape [k]

#     n_samples = len(data_dicts)
#     U_tilde = torch.empty((n_samples, k), device=device)

#     for i, x_dict in enumerate(data_dicts):
#         U_tilde[i] = single_jvp(x_dict)

#     return U_tilde, S

# def vec_to_params(vec, params_template):
#     """将展平向量 vec 按 params_template 形状还原成 tuple"""
#     out = []
#     offset = 0
#     for p in tqdm(params_template, desc='vec to params', leave=False):
#         numel = p.numel()
#         out.append(vec[offset:offset+numel].view_as(p))
#         offset += numel
#     return tuple(out)

# def compute_jvp_sketch(data_dicts, model, k=256, device="cuda"):
#     """
#     流式生成随机投影向量，避免一次性存 [d,k] 矩阵
#     """
#     model.eval()
#     model = model.to(device)

#     params = tuple(model.parameters())
#     d = sum(p.numel() for p in params)

#     n_samples = len(data_dicts)
#     U_tilde = torch.empty((n_samples, k), device=device)

#     # 单样本 JVP
#     # def single_jvp(x_dict, v_params):
#     #     x_dict = {k: v.to(device) for k, v in x_dict.items()}
#     #     def f(_params):
#     #         return functional_call(model, dict(model.named_parameters()), x_dict).logits.flatten()
#     #     jvp_out = jvp(f, (params,), (v_params,))[0]
#     #     return jvp_out.norm()  # 返回标量

#     named_params = dict(model.named_parameters())
    
#     def single_jvp(x_dict, v_params):
#         x_dict = {k: v.to(device) for k, v in x_dict.items()}
        
#         def f(_params):
#             # 用 functional_call 注入替换后的参数
#             out = functional_call(model, _params, (), x_dict)  
#             return out.logits.flatten()
    
#         jvp_out, _ = jvp(f, (named_params,), (dict(zip(named_params.keys(), v_params)),))
#         return jvp_out.norm()

#     for j in tqdm(range(k), desc='compute jvp'):
#         # 生成一个随机方向向量
#         s_j = torch.randn(d, device=device) / (k**0.5)
#         v_params = vec_to_params(s_j, params)

#         # 对所有样本计算在这个方向上的 embedding
#         for i, x_dict in tqdm(enumerate(data_dicts), desc='single jvp', leave=False):
#             U_tilde[i, j] = single_jvp(x_dict, v_params)

#         # 用完立刻释放
#         del s_j, v_params
#         torch.cuda.empty_cache()

#     return U_tilde
def compute_jvp_embeddings(model, dataset, device=None):
    if device is None:
        device = next(model.parameters()).device

    model.eval()

    # 转换成 functional 模型（参数和buffers分离）
    fmodel, params, buffers = make_functional_with_buffers(model)

    # 获取类别数
    with torch.no_grad():
        first_batch = {
            "input_ids": dataset[0]["input_ids"].unsqueeze(0).to(device),
            "attention_mask": dataset[0]["attention_mask"].unsqueeze(0).to(device)
        }
        logits = model(**first_batch).logits
    C = logits.shape[-1]
    n = len(dataset)

    U_all = torch.empty((n, C), dtype=torch.float32, device="cpu")

    for idx, sample in enumerate(dataset):
        inputs = {
            "input_ids": sample["input_ids"].unsqueeze(0).to(device),
            "attention_mask": sample["attention_mask"].unsqueeze(0).to(device)
        }

        # 生成参数空间随机向量 v（Rademacher ±1）
        v_params = [torch.empty_like(p, device=device).bernoulli_(0.5) * 2 - 1 for p in params]

        # 定义纯函数 f：直接调用 functional 模型
        def f(*model_params):
            return fmodel(model_params, buffers, **inputs).logits

        # 计算 J_x v
        u, _ = jvp(f, tuple(params), tuple(v_params), strict=True)  # u: [1, C]

        U_all[idx] = u.squeeze(0).detach().cpu()

        del inputs, v_params, u
        torch.cuda.empty_cache()

    # 保存为 .pt 文件
    return U_all

def load_alpaca_json(file_path):
    data = None
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f) 

    def preprocess_data(item):
        tokenizer = TOKENIZER
        max_len = tokenizer.model_max_length
        # Handle Alpaca data format
        instruction = item.get('instruction', '').strip()
        input_text = item.get('input', '').strip()
        output_text = item.get('output', '').strip()
        if input_text:
            prompt = instruction + '\n' + input_text
        else:
            prompt = instruction
        full_text = prompt + '\n' + output_text
        inputs = tokenizer(full_text, return_tensors='pt', add_special_tokens=False, truncation=True, max_length=max_len)
        
        return {
            "input_ids": inputs["input_ids"].squeeze(0),          # shape [seq_len]
            "attention_mask": inputs["attention_mask"].squeeze(0)
        }
    
    data_dicts = [preprocess_data(e) for e in tqdm(data, desc='tokenize')]

    return data_dicts