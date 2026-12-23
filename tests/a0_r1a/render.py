"""Static architecture diagrams. Figures are documentation, not a workflow."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

from gate import OUT

COLORS = {"native":"#d9ebf5","project":"#deeee3","unresolved":"#f5ddd9","deferred":"#e7e9ed"}


def frame(ax,title):
    ax.set(xlim=(0,12),ylim=(0,7))
    ax.set_axis_off()
    ax.set_title(title,loc="left",fontweight="bold",fontsize=17,pad=12)


def box(ax,x,y,w,h,label,style):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.07,rounding_size=.12",
                               facecolor=COLORS[style],edgecolor="#28505e",lw=1.1))
    ax.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=10,color="#16333d")


def link(ax,start,end,label="",offset=(0,.08)):
    ax.annotate("",end,start,arrowprops={"arrowstyle":"-|>","color":"#3f5e68","lw":1.3})
    if label:
        ax.text((start[0]+end[0])*.5+offset[0],(start[1]+end[1])*.5+offset[1],label,
                ha="center",va="center",fontsize=8,color="#16333d")


def current(ax):
    frame(ax,"Current Level A execution")
    box(ax,.25,5.5,2.4,.85,"Accepted parent\ngeometry, BC, T, state","project")
    box(ax,3.2,5.5,2.45,.85,"Project active set\nand boundary mapping","project")
    box(ax,6.2,5.5,2.4,.85,"Fresh native\nFickianDiffusion","native")
    box(ax,9.15,5.5,2.4,.85,"Eq. (17) attribution\nand Eq. (18) owner sums","project")
    box(ax,9.15,3.66,2.4,.85,"Select growth/retreat\nand common interval","project")
    box(ax,6.2,3.66,2.4,.85,"Stage contact, claims\nand signed inventory","project")
    box(ax,3.2,3.66,2.45,.85,"Audit storage\nand refresh rates","project")
    box(ax,.25,3.66,2.4,.85,"Save and validate\nchild checkpoint","project")
    box(ax,3.2,1.67,2.45,.93,"Refuse transaction\nkeep accepted parent","unresolved")
    box(ax,.25,1.67,2.4,.93,"Next accepted\nparent state","project")
    link(ax,(2.65,5.93),(3.2,5.93))
    link(ax,(5.65,5.93),(6.2,5.93))
    link(ax,(8.6,5.93),(9.15,5.93))
    link(ax,(10.35,5.5),(10.35,4.51))
    link(ax,(9.15,4.08),(8.6,4.08))
    link(ax,(6.2,4.08),(5.65,4.08))
    link(ax,(3.2,4.08),(2.65,4.08),"pass",(0,.19))
    link(ax,(4.425,3.66),(4.425,2.6),"fail",(.28,0))
    link(ax,(1.45,3.66),(1.45,2.6))
    link(ax,(7.4,3.66),(5.65,2.22),"unsupported contact",(-.14,.46))
    ax.text(.25,.78,"Next parent re-enters at top left. An admissible zero-time onset requires a rate refresh before a new interval.",
            fontsize=9,color="#16333d")


def proposed(ax):
    frame(ax,"Conceptual shared OpenPNM boundary · R1b design input")
    box(ax,.25,5.47,3.45,.93,"Shared network + phase properties\nOpenPNM models and BC primitives","native")
    box(ax,4.26,5.47,3.45,.93,"One accepted liquid state\nand revision-bound rate snapshot","project")
    box(ax,8.27,5.47,3.45,.93,"Native vapor solve\non mapped gas paths and BCs","native")
    box(ax,8.27,3.51,3.45,.93,"Reuse Eq. (16)–(18)\nwith one signed owner ledger","project")
    box(ax,4.26,3.51,3.45,.93,"Project transaction boundary\nplan → stage → verify → commit","project")
    box(ax,.25,3.51,3.45,.93,"Retreat contact and support law\nexplicit refusal while unresolved","unresolved")
    box(ax,8.27,1.63,3.45,.93,"Deferred source/outlet and\niterative thermal recoupling","deferred")
    box(ax,4.26,1.63,3.45,.93,"Return accepted state and fresh rates\nor retain previous parent","project")
    link(ax,(3.70,5.94),(4.26,5.94))
    link(ax,(7.71,5.94),(8.27,5.94))
    link(ax,(5.99,5.47),(5.99,4.44))
    link(ax,(9.99,5.47),(9.99,4.44))
    link(ax,(3.7,3.98),(4.26,3.98))
    link(ax,(8.27,3.98),(7.71,3.98))
    link(ax,(5.99,3.51),(5.99,2.56))
    ax.text(.25,.85,"The native solve returns signed interface flux to the project ledger. Native monotone IP remains a comparator.",
            fontsize=9,color="#16333d")


def render(destination=OUT):
    for draw,name in ((current,"current_level_a_execution"),(proposed,"conceptual_shared_workflow")):
        fig,ax = plt.subplots(figsize=(12,6.2),layout="constrained")
        draw(ax)
        ax.legend(handles=[Patch(facecolor=color,edgecolor="#28505e",label=style.capitalize())
                          for style,color in COLORS.items()],loc="lower center",ncols=4,frameon=False)
        file = destination/f"{name}.png"
        with file.open("xb") as stream:
            fig.savefig(stream,format="png",dpi=210,facecolor="white")
        plt.close(fig)
        pixels = plt.imread(file)
        assert pixels.shape[1]>=2400 and pixels[:,:,:3].std()>.03
