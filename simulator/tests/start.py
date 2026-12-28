"""Starts the program like the .bat does: start.py <folder> <page>"""
import runpy
import site
import sys
site.addsitedir(site.getusersitepackages())
sys.dont_write_bytecode = True
folder, page = sys.argv[1:3]
sys.path.insert(0, folder)
if __name__ == "__main__":
    sys.argv = [folder + "\\studio.py", page]
    runpy.run_path(folder + "\\studio.py", run_name="__main__")