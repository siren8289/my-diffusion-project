"""
프로덕션 이미지 생성 스크립트
"""
from pathlib import Path
import torch
from diffusers import StableDiffusionPipeline
import argparse

class DiffusionGenerator:
    def __init__(self):
        """Stable Diffusion 모델 초기화"""
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"📱 Device: {self.device}")
        
        model_id = "runwayml/stable-diffusion-v1-5"
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
        )
        self.pipe = self.pipe.to(self.device)
    
    def generate(self, prompt, output_name="output.png", steps=30, guidance=7.5):
        """이미지 생성 및 저장"""
        print(f"🎨 생성 중: {prompt}")
        
        image = self.pipe(
            prompt=prompt,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=torch.Generator(self.device).manual_seed(42)
        ).images[0]
        
        output_path = Path("outputs") / output_name
        image.save(output_path)
        print(f"✓ 저장: {output_path}")
        return image

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stable Diffusion 이미지 생성")
    parser.add_argument("--prompt", type=str, default="a beautiful sunset")
    parser.add_argument("--output", type=str, default="result.png")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.5)
    
    args = parser.parse_args()
    
    # 출력 폴더 생성
    Path("outputs").mkdir(exist_ok=True)
    
    # 생성
    generator = DiffusionGenerator()
    generator.generate(
        prompt=args.prompt,
        output_name=args.output,
        steps=args.steps,
        guidance=args.guidance
    )
