"""Official zero-shot prompt with explicit thinking and bounded middle truncation."""
LIMIT=131072
CAP=8192
RESERVE=512


def chat_ids(tokenizer,text):
    result=tokenizer.apply_chat_template([{'role':'user','content':text}],
        tokenize=True,add_generation_prompt=True,enable_thinking=True)
    if hasattr(result,'input_ids'):result=result.input_ids
    if result and isinstance(result[0],list):result=result[0]
    return list(result)


def fit_prompt(tokenizer,text,limit=LIMIT,cap=CAP,reserve=RESERVE):
    ceiling=limit-cap-reserve
    if ceiling<1:raise ValueError('no prompt headroom')
    original=chat_ids(tokenizer,text)
    if len(original)<=ceiling:return original,len(original),False
    raw=tokenizer.encode(text,add_special_tokens=False)
    budget=ceiling-len(chat_ids(tokenizer,''))-8
    for _ in range(64):
        if budget<1:raise ValueError('chat wrapper exceeds prompt ceiling')
        left=budget//2;right=budget-left
        retained=raw[:left]+raw[-right:]
        body=tokenizer.decode(retained,skip_special_tokens=True)
        encoded=chat_ids(tokenizer,body)
        if len(encoded)<=ceiling:return encoded,len(original),True
        budget-=max(8,len(encoded)-ceiling+8)
    raise ValueError('middle truncation failed')
