import json
import random
import numpy as np
import torch
import os

def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def menu_json_parse(description):
    try:
        description = json.loads(description)[0]
         
        choiceContent = "菜品描述"
        
        res_ = {
            choiceContent:[]
        }
         
        for idx, desc in enumerate(description):

            if "choiceType" in desc and 'content' in desc:
                choiceContent = desc["content"].replace(' ', '').replace("\n", "")
                if choiceContent not in res_:
                    res_[choiceContent] = []
                    
            else:       
                desc_set = []
                
                if "content" in desc:
                    newline = "\n"
                    desc_set.append( f"菜品名称：{desc['content'].replace(' ', '').replace(newline, '')}" )
                    
                if "price" in desc: 
                    desc_set.append(f"菜品价格：{desc['price']}")
                    
                if "specification" in desc:
                    desc_set.append(f"菜品数量：{desc['specification'].replace(' ', '')}")
 
                res_[choiceContent].append('，'.join(desc_set))
                
    except Exception as e:
        print(e)
        return ''

    food_desc_list = []

    idx = 1
    for choiceContent in res_:
        res_str_ = ""
        if len(res_[choiceContent]) != 0:
            res_str_ += f"{idx}.{choiceContent}："
            res_str_ += '; '.join([f"<{idx+1}> {food}" for idx,food in enumerate(res_[choiceContent]) ])
            food_desc_list.append(res_str_)
            idx += 1
            
    return ' '.join(food_desc_list)