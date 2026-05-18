import os

def get_project_root()->str:
    ##获取工程所在根目录
    #当前文件的绝对路径
    current_file=os.path.abspath(__file__)
    #获取东城的根目录，来获取文件所在文件夹的绝对路径
    current_dir=os.path.dirname(current_file)
    #获取最终工程跟目录
    project_root=os.path.abspath(os.path.join(current_dir,os.pardir))
    return project_root

def get_abs_path(relative_path:str)->str:
    project_root=get_project_root()
    return os.path.join(project_root,relative_path)