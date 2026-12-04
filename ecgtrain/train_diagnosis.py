from ecgtrain import mvp
from ecgtrain import train_fastpatch as trainer

original_prompt_for = mvp.prompt_for

def diagnosis_prompt(e):
    if e.sample.task.value == 'diagnosis':
        return (e.sample.question.text+'\n\n'
                +'Return only a comma-separated list of PTB-XL SCP statement codes. Do not include explanations.')
    return original_prompt_for(e)

# use the diagnosis prompt for this trainer process
mvp.SUPPORTED = mvp.SUPPORTED | {'diagnosis'}
mvp.prompt_for = diagnosis_prompt

if __name__ == '__main__':
    trainer.main()
